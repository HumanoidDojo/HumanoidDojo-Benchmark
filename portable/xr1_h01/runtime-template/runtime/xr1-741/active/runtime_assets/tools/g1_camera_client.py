"""Simulation camera diagnostics that respect capture rate and scene pauses."""
import math
import json
from pathlib import Path
import queue
import threading
import time


class CaptureCameraClient:
    """Reuse SONIC's latest-only transport and image schema, with local diagnostics.

    A missing new packet between scheduled camera frames is normal. Source
    timestamps remain unchanged; the collector separately rejects stale frames.
    """
    def __init__(self, client, *, max_age=.5, expected_fps=50, enabled=True,
                 clock=time.monotonic, wall_clock=time.time, emit=print, decode=None,
                 diagnostics_path=None):
        self.client = client
        self.max_age = max_age
        self.expected_fps = expected_fps
        self.enabled = enabled
        self.clock, self.wall_clock, self.emit = clock, wall_clock, emit
        if decode is None:
            from gear_sonic.camera.sensor_server import ImageMessageSchema
            decode = lambda raw: ImageMessageSchema.deserialize(raw).asdict()
        self.decode = decode
        self.active = False
        self.latest = None
        self.last_new = self.clock()
        self.last_warning = self.last_info = -float('inf')
        self._diagnostic_started = self.clock()
        self._diagnostic_counts = {'polls': 0, 'received': 0, 'decoded': 0}
        self._diagnostic_window = dict(self._diagnostic_counts)
        self._diagnostic_metrics = {}
        self._diagnostic_last = None
        self._diagnostic_previous_receive = None
        self._diagnostic_errors = 0
        self._diagnostic_queue = self._diagnostic_thread = None
        self._diagnostics_path = Path(diagnostics_path) if diagnostics_path is not None else None
        if self._diagnostics_path is not None:
            try:
                self._diagnostic_queue = queue.Queue(maxsize=1)
                self._diagnostic_thread = threading.Thread(target=self._write_diagnostics,
                    name='camera-client-diagnostics', daemon=True)
                self._diagnostic_thread.start()
            except Exception:
                self._diagnostic_errors += 1

    def _write_diagnostics(self):
        try:
            self._diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
            with self._diagnostics_path.open('a', encoding='utf-8') as stream:
                while True:
                    row = self._diagnostic_queue.get()
                    if row is None:
                        return
                    try:
                        stream.write(row + '\n')
                        stream.flush()
                    except Exception:
                        self._diagnostic_errors += 1
        except Exception:
            self._diagnostic_errors += 1

    def _metric(self, name, value):
        if not math.isfinite(value):
            return
        row = self._diagnostic_metrics.setdefault(name,
            {'count': 0, 'sum': 0., 'min': value, 'max': value, 'last': value})
        row['count'] += 1
        row['sum'] += value
        row['min'], row['max'], row['last'] = min(row['min'], value), max(row['max'], value), value

    def _safe_emit(self, text):
        try:
            self.emit(text)
        except Exception:
            self._diagnostic_errors += 1

    def _diagnostics(self, now, wall, *, force=False):
        try:
            if not force and now-self._diagnostic_started < 5.:
                return
            ages = {name: (wall-float(stamp))*1000 for name, stamp in
                    (self.latest or {}).get('timestamps', {}).items()}
            ages = {name: value if math.isfinite(value) else None for name, value in ages.items()}
            row = {'kind': 'camera_client_latency', 'unix_s': wall,
                'window_s': now-self._diagnostic_started, 'active': bool(self.active),
                'counts_total': dict(self._diagnostic_counts), 'counts_window': dict(self._diagnostic_window),
                'timings_ms_window': {name: {'count': v['count'], 'mean': v['sum']/v['count'],
                    'min': v['min'], 'max': v['max'], 'last': v['last']}
                    for name, v in self._diagnostic_metrics.items()},
                'source_age_ms': ages, 'no_new_packet_gap_ms': (now-self.last_new)*1000,
                'expected_fps': self.expected_fps, 'source_age_limit_ms': self.max_age*1000,
                'new_packet_warning_limit_ms': self.gap_limit*1000,
                'latest_packet': self._diagnostic_last, 'diagnostic_errors': self._diagnostic_errors}
            encoded = json.dumps(row, allow_nan=False, separators=(',', ':'))
            self._safe_emit(encoded)
            if self._diagnostic_queue is not None:
                try:
                    self._diagnostic_queue.put_nowait(encoded)
                except queue.Full:
                    try:
                        self._diagnostic_queue.get_nowait()
                        self._diagnostic_queue.put_nowait(encoded)
                    except (queue.Empty, queue.Full):
                        pass
            self._diagnostic_started = now
            self._diagnostic_window = dict.fromkeys(self._diagnostic_counts, 0)
            self._diagnostic_metrics.clear()
        except Exception:
            self._diagnostic_errors += 1

    def set_active(self, active):
        # Clear cached images at every scene boundary, including a new running
        # epoch. The collector also verifies timestamps against that boundary.
        self.active = active and self.enabled
        self.latest = None
        self.last_new = self.clock()
        self.last_warning = self.last_info = -float('inf')
        self._diagnostic_previous_receive = None

    def configure(self, cameras):
        rates = [float(camera['requested_fps']) for camera in cameras.values()]
        if rates and all(math.isfinite(rate) and rate > 0 for rate in rates):
            self.expected_fps = min(rates)

    @property
    def gap_limit(self):
        # Allow 2.5 frame periods for render/poll jitter, but never extend the
        # dataset's source-age limit. At 10 Hz this is 250 ms, at 50 Hz 100 ms.
        return min(self.max_age, max(.1, 2.5 / self.expected_fps))

    def read(self, blocking=False, **kwargs):
        receive_started = time.perf_counter()
        raw = (self.client.receive_message() if blocking else
               self.client.receive_message_nonblocking(timeout_ms=0))
        received_mono, received_wall = self.clock(), self.wall_clock()
        receive_ms = (time.perf_counter()-receive_started)*1000
        try:
            self._diagnostic_counts['polls'] += 1
            self._diagnostic_window['polls'] += 1
            self._metric('receive_call_ms', receive_ms)
            if raw is not None:
                self._diagnostic_counts['received'] += 1
                self._diagnostic_window['received'] += 1
        except Exception:
            self._diagnostic_errors += 1
        if not self.active:
            return None  # Waiting/reset scenes intentionally publish no images.
        if raw is not None:
            decode_started = time.perf_counter()
            self.latest = self.decode(raw)
            decode_ms = (time.perf_counter()-decode_started)*1000
            self.last_new = self.clock()
            try:
                self._diagnostic_counts['decoded'] += 1
                self._diagnostic_window['decoded'] += 1
                self._metric('decode_ms', decode_ms)
                if self._diagnostic_previous_receive is not None:
                    self._metric('packet_receive_gap_ms', (received_mono-self._diagnostic_previous_receive)*1000)
                self._diagnostic_previous_receive = received_mono
                stamps = dict((self.latest or {}).get('timestamps', {}))
                for stamp in stamps.values():
                    self._metric('source_age_at_receive_ms', (received_wall-float(stamp))*1000)
                    self._metric('source_age_after_decode_ms', (self.wall_clock()-float(stamp))*1000)
                self._diagnostic_last = {'received_unix_s': received_wall,
                    'decoded_unix_s': self.wall_clock(), 'source_timestamps': stamps,
                    'receive_call_ms': receive_ms, 'decode_ms': decode_ms,
                    'raw_bytes': len(raw) if isinstance(raw, (bytes, bytearray, memoryview)) else None}
            except Exception:
                self._diagnostic_errors += 1
        now, wall = self.clock(), self.wall_clock()
        ages = {name: wall - float(stamp)
                for name, stamp in (self.latest or {}).get('timestamps', {}).items()}
        problem = None
        for name, age in ages.items():
            if not math.isfinite(age) or not 0 <= age <= self.max_age:
                problem = f'{name} capture age={age*1000:.1f}ms (limit={self.max_age*1000:.0f}ms)'
                break
        gap = now - self.last_new
        if problem is None and gap > self.gap_limit:
            problem = (f'no new frame for {gap*1000:.1f}ms '
                       f'(expected {self.expected_fps:g}Hz; warning after {self.gap_limit*1000:.0f}ms)')
        if problem is not None and now - self.last_warning >= 2:
            self._safe_emit('[WARNING] Camera stream: ' + problem)
            self.last_warning = now
        elif raw is not None and problem is None and now - self.last_info >= 5:
            for name, age in ages.items():
                self._safe_emit(f'[Camera info] Image latency for {name}: {age*1000:.2f} ms '
                                '(capture to decode)')
            self.last_info = now
        self._diagnostics(now, wall)
        return self.latest

    def close(self):
        try:
            self._diagnostics(self.clock(), self.wall_clock(), force=True)
            if self._diagnostic_thread is not None and self._diagnostic_thread.is_alive():
                self._diagnostic_queue.put(None, timeout=.5)
                self._diagnostic_thread.join(timeout=1.)
        except Exception:
            self._diagnostic_errors += 1
        self.client.close()
