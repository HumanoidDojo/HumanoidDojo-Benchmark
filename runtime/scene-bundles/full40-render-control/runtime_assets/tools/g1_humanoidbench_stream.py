"""Relay MuJoCo tactile and Isaac JPEGs through the existing capture protocol.

Only the isolated data-collection Python needs pyzmq/msgpack. Physics sends
bounded datagrams; the renderer sends framed JPEG groups on its own socket.
Small spatial_randomization case summaries travel unchanged with tactile
packets; they are independent of the fixed camera configuration metadata.
"""
import argparse
from collections import Counter
import json
import math
import select
import socket
import struct
import time

from g1_capture_stream import recv_exact, unpack_images


class RelayDiagnostics:
    """Bounded, observational statistics; never change transport decisions.

    This process already owns capture_stream.log. One JSON line per second
    reports totals/window counts and timing aggregates, with no image content.
    Logging errors are swallowed so diagnostics cannot terminate the relay.
    """
    def __init__(self, emit=print, interval_s=1.):
        self.emit, self.interval_s = emit, interval_s
        self.started = self.window_started = time.monotonic()
        self.counts, self.window_counts = Counter(), Counter()
        self.rejections, self.window_rejections = Counter(), Counter()
        self.metrics, self.last = {}, None
        self.previous_receive = None
        self.errors = 0

    def _metric(self, name, value):
        if value is None or not math.isfinite(float(value)):
            return
        value = float(value)
        row = self.metrics.setdefault(name, {'count': 0, 'sum': 0., 'min': value, 'max': value, 'last': value})
        row['count'] += 1
        row['sum'] += value
        row['min'], row['max'], row['last'] = min(row['min'], value), max(row['max'], value), value

    def record(self, packet, tactile, *, received_unix_s, received_mono_s,
               recv_ms, unpack_ms, pack_ms, send_ms, published_unix_s, rejected_reason,
               payload_bytes):
        try:
            result = 'camera_published' if published_unix_s is not None else 'camera_rejected'
            for name in ('camera_received', result):
                self.counts[name] += 1
                self.window_counts[name] += 1
            if rejected_reason:
                self.rejections[rejected_reason] += 1
                self.window_rejections[rejected_reason] += 1
            source = float(packet['source_unix_s'])
            values = {'source_age_receive_ms': (received_unix_s-source)*1000,
                      'camera_recv_ms': recv_ms, 'jpeg_unpack_ms': unpack_ms,
                      'msgpack_ms': pack_ms, 'zmq_send_ms': send_ms}
            if self.previous_receive is not None:
                values['camera_receive_gap_ms'] = (received_mono_s-self.previous_receive)*1000
            self.previous_receive = received_mono_s
            if published_unix_s is not None:
                values['source_age_publish_ms'] = (published_unix_s-source)*1000
            renderer = packet.get('camera_latency') or {}
            for stamp, label in (
                    ('renderer_ready_unix_s', 'renderer_ready_to_relay_receive_ms'),
                    ('capture_done_unix_s', 'capture_done_to_relay_receive_ms'),
                    ('source_received_unix_s', 'source_received_to_relay_receive_ms'),
                    ('preview_send_done_unix_s', 'preview_done_to_relay_receive_ms')):
                if renderer.get(stamp) is not None:
                    values[label] = (received_unix_s-float(renderer[stamp]))*1000
            for name, value in values.items():
                self._metric(name, value)
            self.last = {'epoch': packet.get('epoch'), 'sequence': packet.get('sequence'),
                'camera_status': packet.get('status'),
                'simulation_epoch': (tactile or {}).get('simulation_epoch'),
                'simulation_state': (tactile or {}).get('simulation_state'),
                'source_unix_s': source, 'relay_received_unix_s': received_unix_s,
                'relay_published_unix_s': published_unix_s,
                'published': published_unix_s is not None, 'rejected_reason': rejected_reason,
                'jpeg_bytes': payload_bytes, 'timings_ms': values,
                'renderer_camera_latency': renderer}
        except Exception:
            self.errors += 1

    def emit_if_due(self, tactile=None, *, force=False):
        try:
            now = time.monotonic()
            if not force and now-self.window_started < self.interval_s:
                return
            metrics = {name: {'count': v['count'], 'mean': v['sum']/v['count'],
                             'min': v['min'], 'max': v['max'], 'last': v['last']}
                       for name, v in self.metrics.items()}
            record = {'kind': 'camera_relay_latency', 'unix_s': time.time(),
                'window_s': now-self.window_started, 'uptime_s': now-self.started,
                'counts_total': dict(self.counts), 'counts_window': dict(self.window_counts),
                'rejected_total': dict(self.rejections), 'rejected_window': dict(self.window_rejections),
                'timings_ms_window': metrics, 'latest_camera': self.last,
                'simulation_epoch': (tactile or {}).get('simulation_epoch'),
                'simulation_state': (tactile or {}).get('simulation_state'),
                'diagnostic_errors': self.errors}
            self.emit(json.dumps(record, allow_nan=False, separators=(',', ':')), flush=True)
            self.window_started = now
            self.window_counts.clear()
            self.window_rejections.clear()
            self.metrics.clear()
        except Exception:
            self.errors += 1


def camera_rejection_reason(packet, tactile, now):
    """Diagnostic explanation of the existing camera_is_current predicate."""
    try:
        if tactile is None:
            return 'no_simulation_packet'
        if packet['epoch'] != tactile['simulation_epoch']:
            return 'epoch_mismatch'
        if packet['status'] != 'running':
            return 'camera_not_running'
        if tactile['simulation_state'] != 'running':
            return 'simulation_not_running'
        age = now-packet['source_unix_s']
        if not math.isfinite(age):
            return 'invalid_source_timestamp'
        if age < 0:
            return 'future_source_timestamp'
        if age > .5:
            return 'source_age_over_500ms'
        return None
    except Exception:
        return 'diagnostic_unavailable'


def send_images(sock, packet, images):
    packet = dict(packet, image_sizes={k: len(v) for k, v in images.items()})
    meta = json.dumps(packet, allow_nan=False).encode()
    payload = b''.join(images.values())
    sock.sendall(struct.pack('!II', len(meta), len(payload))+meta+payload)


def camera_is_current(packet, tactile, now):
    return (tactile is not None and packet['epoch'] == tactile['simulation_epoch']
            and packet['status'] == 'running' and tactile['simulation_state'] == 'running'
            and 0 <= now-packet['source_unix_s'] <= .5)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tactile-fd', type=int, required=True)
    p.add_argument('--camera-fd', type=int)
    p.add_argument('--camera-mode', choices=('live', 'deferred'), default='live')
    p.add_argument('--tactile-port', type=int, default=15558)
    p.add_argument('--camera-port', type=int, default=15555)
    args = p.parse_args()
    if args.camera_mode == 'live' and args.camera_fd is None:
        p.error('--camera-fd is required for live mode')
    import msgpack
    import zmq
    context = zmq.Context()
    tactile_pub = context.socket(zmq.PUB)
    camera_pub = context.socket(zmq.PUB) if args.camera_mode == 'live' else None
    tactile = socket.socket(fileno=args.tactile_fd)
    camera = socket.socket(fileno=args.camera_fd) if args.camera_fd is not None else None
    if camera is not None:
        camera.settimeout(2)
    try:
        pubs = [(tactile_pub, args.tactile_port)]
        if camera_pub is not None:
            pubs.append((camera_pub, args.camera_port))
        for pub, port in pubs:
            pub.setsockopt(zmq.SNDHWM, 4)
            pub.setsockopt(zmq.LINGER, 0)
            pub.bind(f'tcp://127.0.0.1:{port}')
        tactile.send(b'READY')
        latest, metadata = None, None
        diagnostics = RelayDiagnostics()
        while True:
            inputs = [tactile] + ([camera] if camera is not None else [])
            ready, _, _ = select.select(inputs, [], [], 1)
            # Always process simulation boundaries before image delivery.
            if tactile in ready:
                if args.camera_mode == 'deferred':
                    from g1_scene_recording import MAX_PACKET_BYTES
                    raw, _, flags, _ = tactile.recvmsg(MAX_PACKET_BYTES)
                    if flags & socket.MSG_TRUNC:
                        raise ValueError('Oversized deferred scene/tactile datagram was truncated')
                else:
                    raw = tactile.recv(1_000_000)
                if not raw:
                    break
                # Preserve the case summary and its simulation_epoch together.
                # Deferred snapshots and static camera metadata pass through
                # unchanged; the relay does not load scene assets or render.
                latest = json.loads(raw)
                if metadata:
                    latest['camera_metadata'] = metadata
                tactile_pub.send(b'dex3_tactile '+json.dumps(latest).encode())
            if camera in ready:
                try:
                    receive_started = time.perf_counter()
                    n_meta, n_jpeg = struct.unpack('!II', recv_exact(camera, 8))
                    if n_meta > 1_000_000 or n_jpeg > 12_000_000:
                        raise ValueError('Oversized Isaac camera packet')
                    packet = json.loads(recv_exact(camera, n_meta))
                    payload = recv_exact(camera, n_jpeg)
                    received_unix_s, received_mono_s = time.time(), time.monotonic()
                    recv_ms = (time.perf_counter()-receive_started)*1000
                    unpack_started = time.perf_counter()
                    images = unpack_images(packet, payload)
                    unpack_ms = (time.perf_counter()-unpack_started)*1000
                except EOFError:
                    if args.camera_mode == 'live':
                        break
                    camera.close()
                    camera = None
                    continue
                metadata = packet['camera_metadata']
                decision_unix_s = time.time()
                pack_ms = send_ms = published_unix_s = None
                rejected_reason = None
                if camera_pub is not None and camera_is_current(packet, latest, decision_unix_s):
                    pack_started = time.perf_counter()
                    message = msgpack.packb({'timestamps': {v: packet['source_unix_s'] for v in images},
                                            'images': images}, use_bin_type=True)
                    pack_ms = (time.perf_counter()-pack_started)*1000
                    send_started = time.perf_counter()
                    camera_pub.send(message)
                    send_ms = (time.perf_counter()-send_started)*1000
                    published_unix_s = time.time()
                else:
                    rejected_reason = camera_rejection_reason(packet, latest, decision_unix_s)
                diagnostics.record(packet, latest, received_unix_s=received_unix_s,
                    received_mono_s=received_mono_s, recv_ms=recv_ms, unpack_ms=unpack_ms,
                    pack_ms=pack_ms, send_ms=send_ms, published_unix_s=published_unix_s,
                    rejected_reason=rejected_reason, payload_bytes=n_jpeg)
            diagnostics.emit_if_due(latest)
    finally:
        if 'diagnostics' in locals():
            diagnostics.emit_if_due(latest, force=True)
        tactile.close()
        if camera is not None:
            camera.close()
        tactile_pub.close()
        if camera_pub is not None:
            camera_pub.close()
        context.term()


if __name__ == '__main__':
    main()
