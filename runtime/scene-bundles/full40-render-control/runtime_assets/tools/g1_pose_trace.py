"""Optional timing-only tracing of SDK -> pose -> ZMQ -> data collector.

No motion data, freshness thresholds or SONIC wire messages are changed.
Use wall time to correlate processes; monotonic time measures local durations.
"""
import json
from pathlib import Path
import queue
import threading
import time
import uuid


class TraceWriter:
    """Bounded asynchronous diagnostics; slow disk must not block control."""
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open('a')
        self.run_id = uuid.uuid4().hex[:12]
        self.pending = queue.Queue(maxsize=2048)
        self.dropped = 0
        self.error = None
        self.closed = False
        self.thread = threading.Thread(target=self._write, daemon=True)
        self.thread.start()
        self.emit('trace_start')

    def emit(self, event, **fields):
        if self.closed or self.error is not None:
            return
        record = dict(event=event, unix_s=time.time(), mono_s=time.monotonic(),
                      run_id=self.run_id, dropped=self.dropped, **fields)
        try:
            self.pending.put_nowait(record)
        except queue.Full:
            self.dropped += 1

    def _write(self):
        try:
            last_flush = time.monotonic()
            while True:
                record = self.pending.get()
                if record is None:
                    break
                self.stream.write(json.dumps(record, allow_nan=False) + '\n')
                if time.monotonic() - last_flush > .5:
                    self.stream.flush(); last_flush = time.monotonic()
        except Exception as exc:
            self.error = str(exc)
            print(f'Pose timing log failed: {exc}', flush=True)
        finally:
            self.stream.close()

    def close(self):
        if self.closed:return
        self.emit('trace_end')
        self.closed = True
        try:
            self.pending.put(None, timeout=1)
        except queue.Full:
            return
        self.thread.join(timeout=2)


def pose_fields(raw):
    from g1_teleop_monitor import scalar_fields
    values = scalar_fields(raw, b'pose', {'frame_index', 'timestamp_realtime', 'timestamp_monotonic'})
    return dict(frame_last=values.get('frame_index'),
                sdk_read_unix_s=values.get('timestamp_realtime'),
                sdk_read_mono_s=values.get('timestamp_monotonic'))


class PoseArrivalObserver:
    """Independent read-only subscriber; does not consume the collector's queue."""
    def __init__(self, endpoint, trace):
        self.endpoint, self.trace = endpoint, trace
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        import zmq
        context = zmq.Context()
        socket = context.socket(zmq.SUB)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.SUBSCRIBE, b'pose')
        socket.setsockopt(zmq.CONFLATE, 1)
        last = None
        try:
            socket.connect(self.endpoint)
            while not self.stop.is_set():
                if not socket.poll(25):
                    continue
                raw = socket.recv()
                now = time.monotonic()
                try:
                    fields = pose_fields(raw)
                except (ValueError, KeyError, TypeError, IndexError):
                    self.trace.emit('observer_invalid_packet')
                    continue
                self.trace.emit('pose_observed', observed_mono_s=now,
                                gap_ms=None if last is None else (now-last)*1000,
                                **fields)
                last = now
        except Exception as exc:
            self.trace.emit('observer_error', error=str(exc))
        finally:
            socket.close(); context.term()

    def close(self):
        self.stop.set(); self.thread.join(timeout=2)


def install_pico_trace(manager, path):
    """Instrument the installed manager in memory, keeping upstream files intact."""
    trace = TraceWriter(path)
    local = threading.local()
    sdk = dict(last_poll_mono_s=None, last_change_mono_s=None, device_stamp_ns=None)
    original_xrt = manager.xrt

    class SDKProxy:
        def __getattr__(self, name):
            return getattr(original_xrt, name)

        def get_time_stamp_ns(self):
            stamp = original_xrt.get_time_stamp_ns()
            now = time.monotonic()
            poll_gap = None if sdk['last_poll_mono_s'] is None else now-sdk['last_poll_mono_s']
            if stamp != sdk['device_stamp_ns']:
                gap = None if sdk['last_change_mono_s'] is None else now-sdk['last_change_mono_s']
                if gap is not None and gap > .04:
                    trace.emit('sdk_update_gap', gap_ms=gap*1000,
                               poll_gap_ms=None if poll_gap is None else poll_gap*1000,
                               device_stamp_ns=int(stamp))
                sdk.update(last_change_mono_s=now, device_stamp_ns=int(stamp))
            sdk['last_poll_mono_s'] = now
            return stamp

        def get_body_joints_pose(self):
            start = time.monotonic()
            result = original_xrt.get_body_joints_pose()
            elapsed = time.monotonic()-start
            if elapsed > .01:
                trace.emit('sdk_body_read_slow', duration_ms=elapsed*1000)
            return result

    manager.xrt = SDKProxy()
    get_latest = manager.PicoReader.get_latest

    def traced_latest(reader):
        sample = get_latest(reader)
        current = getattr(local, 'current', None)
        if current is not None and sample is not None:
            current.update(device_stamp_ns=int(sample.get('timestamp_ns', 0)),
                           sdk_read_unix_s=float(sample.get('timestamp_realtime', 0)),
                           sdk_read_mono_s=float(sample.get('timestamp_monotonic', 0)),
                           sample_age_at_use_ms=(time.monotonic()-sample.get('timestamp_monotonic', 0))*1000)
        return sample

    manager.PicoReader.get_latest = traced_latest

    def timed(function, field):
        def wrapped(*args, **kwargs):
            start = time.monotonic()
            try:
                return function(*args, **kwargs)
            finally:
                current = getattr(local, 'current', None)
                if current is not None:
                    current[field] = current.get(field, 0.) + (time.monotonic()-start)*1000
        return wrapped

    manager.compute_from_body_poses = timed(manager.compute_from_body_poses, 'body_compute_ms')
    manager.compute_hand_joints_from_inputs = timed(manager.compute_hand_joints_from_inputs, 'hand_compute_ms')
    manager.ThreePointPose.process_smpl_pose = timed(manager.ThreePointPose.process_smpl_pose, 'vr_compute_ms')
    original_init = manager.PoseStreamer.__init__
    original_run = manager.PoseStreamer.run_once
    last_iteration = None

    def traced_init(streamer, *args, **kwargs):
        original_init(streamer, *args, **kwargs)
        original_socket = streamer.socket

        class SenderProxy:
            def __getattr__(self, name):
                return getattr(original_socket, name)

            def send(self, raw, *send_args, **send_kwargs):
                start = time.monotonic()
                result = original_socket.send(raw, *send_args, **send_kwargs)
                end = time.monotonic()
                fields = dict(getattr(local, 'current', None) or {})
                fields.update(frame_first=int(streamer.frame_buffer['frame_index'][0]),
                              frame_last=int(streamer.frame_buffer['frame_index'][-1]),
                              send_ms=(end-start)*1000, send_mono_s=end)
                if fields.get('sdk_read_mono_s'):
                    fields['sdk_read_to_send_ms'] = (end-fields['sdk_read_mono_s'])*1000
                trace.emit('pose_sent', **fields)
                if getattr(local, 'current', None) is not None:
                    local.current['sent'] = True
                return result

        streamer.socket = SenderProxy()

    def traced_run(streamer, *args, **kwargs):
        nonlocal last_iteration
        start = time.monotonic()
        current = dict(start_mono_s=start, step_before=int(streamer.step), sent=False,
                       iteration_gap_ms=None if last_iteration is None else (start-last_iteration)*1000,
                       prev_device_stamp_ns=streamer.prev_stamp_ns,
                       next_target_ns=streamer.next_target_ns)
        last_iteration = start
        local.current = current
        try:
            return original_run(streamer, *args, **kwargs)
        finally:
            current.update(duration_ms=(time.monotonic()-start)*1000,
                           step_after=int(streamer.step), sdk_status=sdk.copy())
            trace.emit('pose_iteration', **current)
            local.current = None

    manager.PoseStreamer.__init__ = traced_init
    manager.PoseStreamer.run_once = traced_run
    return trace
