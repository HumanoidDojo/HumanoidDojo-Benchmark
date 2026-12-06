"""CPU-only checks of the real Isaac-loop instrumentation; imports no Isaac/DDS."""
import ast
from collections import deque
import io
import json
import math
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest


SOURCE = Path(__file__).with_name('g1_humanoidbench_isaac.py')
TREE = ast.parse(SOURCE.read_text())
PROFILER = next(node for node in TREE.body if isinstance(node, ast.ClassDef)
                and node.name == 'CameraLatencyProfiler')
NAMESPACE = dict(deque=deque, json=json, math=math, Path=Path, time=time)
exec(compile(ast.Module(body=[PROFILER], type_ignores=[]), str(SOURCE), 'exec'), NAMESPACE)
CameraLatencyProfiler = NAMESPACE['CameraLatencyProfiler']
MAIN = next(node for node in TREE.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
LOOP = next(node for node in ast.walk(MAIN) if isinstance(node, ast.While)
            and isinstance(node.test, ast.Call) and isinstance(node.test.func, ast.Attribute)
            and node.test.func.attr == 'is_running')
LOOP_CODE = compile(ast.Module(body=[LOOP], type_ignores=[]), str(SOURCE), 'exec')


class CameraLatencyChecks(unittest.TestCase):
    def test_first_and_one_hz_and_bounded_percentiles(self):
        with tempfile.TemporaryDirectory() as folder:
            clock = [10.]
            profiler = CameraLatencyProfiler(folder, clock=lambda: clock[0], wall_clock=lambda: 100.)
            for value in range(600):
                clock[0] = 10.+value*.01
                profiler.record(dict(sequence=value, timings_ms=dict(total_ms=float(value))))
            rows = [json.loads(line) for line in profiler.path.read_text().splitlines()]
            self.assertEqual(len(rows), 6)
            self.assertEqual(rows[0]['frame']['sequence'], 0)
            self.assertTrue(all(b['frame']['sequence']-a['frame']['sequence'] >= 100
                                for a, b in zip(rows, rows[1:])))
            stats = profiler.summary(recent=True)
            self.assertEqual(stats['image_groups'], 600)
            self.assertEqual(stats['timings_ms']['total_ms']['rolling_count'], 512)
            self.assertEqual(stats['timings_ms']['total_ms']['rolling_p50'], 343.5)
            self.assertEqual(len(stats['recent_frames']), 8)
            json.dumps(stats, allow_nan=False)

    def test_log_failure_does_not_raise(self):
        with tempfile.TemporaryDirectory() as folder:
            profiler = CameraLatencyProfiler(Path(folder)/'missing')
            profiler.record(dict(timings_ms=dict(total_ms=1.)))
            self.assertEqual(profiler.log_errors, 1)
            self.assertEqual(profiler.image_groups, 1)

    def run_real_loop(self, *, fail_dataset=False):
        with tempfile.TemporaryDirectory() as folder:
            source = dict(epoch='epoch', status='running', sequence=42,
                          sim_time=1.5, source_unix_s=time.time()-.01)
            metadata = {'ego_view': {'requested_fps': 20}}
            sent = []
            profiler = CameraLatencyProfiler(folder)
            active = iter([True, False])

            def send_images(sock, packet, images):
                sent.append((sock, json.loads(json.dumps(packet)), dict(images)))
                if sock == 'dataset' and fail_dataset:
                    raise TimeoutError('synthetic send timeout')

            class FakeImage:
                @staticmethod
                def fromarray(rgb):
                    return FakeImage()

                def save(self, stream, **kwargs):
                    stream.write(b'jpeg')

            engine = SimpleNamespace(sync=lambda: None,
                                     pose_error=lambda: dict(position_m=0., rotation_rad=0.))
            scope = dict(time=SimpleNamespace(monotonic=time.monotonic,
                                             perf_counter=time.perf_counter, time=time.time,
                                             sleep=lambda seconds: None),
                         app=SimpleNamespace(is_running=lambda: next(active), update=lambda: None),
                         state=object(), recv_latest=lambda state: b'state',
                         decode_state=lambda raw, env: dict(source), env=object(), engine=engine,
                         update_cameras=lambda: None, timeline=SimpleNamespace(is_playing=lambda: False),
                         frames=0, max_error=0., max_rotation_error=0., last_meta=None,
                         last_state_wall=time.monotonic(), annotators={'ego_view': object()},
                         args=SimpleNamespace(capture_camera_fps=20, output_dir=Path(folder), render_hz=30),
                         last_frame=-1, last_capture=-float('inf'), empty_attempts=0,
                         camera_error_since=None, camera_error=None,
                         last_status_write=-float('inf'),
                         last_source_received_unix_s=None, last_sync_done_unix_s=None,
                         last_source_age_at_receive_ms=None, camera_latency=profiler,
                         capture_isaac_rgb=lambda *args: {'ego_view': object()},
                         rep=SimpleNamespace(orchestrator=object()), CameraFrameUnavailable=RuntimeError,
                         io=io, Image=FakeImage, metadata=metadata,
                         return_socket='preview', camera_socket='dataset', send_images=send_images,
                         image_groups=0, ready_sent=True, reply=lambda **kwargs: None,
                         json=json)
            if fail_dataset:
                with self.assertRaisesRegex(TimeoutError, 'synthetic'):
                    exec(LOOP_CODE, scope)
            else:
                exec(LOOP_CODE, scope)
            self.assertEqual([row[0] for row in sent], ['preview', 'dataset'])
            self.assertEqual(profiler.image_groups, 1)
            for _, packet, _ in sent:
                for key, value in source.items():
                    self.assertEqual(packet[key], value)
                self.assertEqual(packet['camera_metadata'], metadata)
                diag = packet['camera_latency']
                self.assertLessEqual(diag['sync_done_unix_s'], diag['capture_done_unix_s'])
                self.assertLessEqual(diag['capture_done_unix_s'], diag['renderer_ready_unix_s'])
            self.assertIsNone(sent[0][1]['camera_latency']['preview_send_done_unix_s'])
            self.assertIsNotNone(sent[1][1]['camera_latency']['preview_send_done_unix_s'])
            row = json.loads(profiler.path.read_text().splitlines()[0])['frame']
            self.assertEqual(row['source_sim_time'], 1.5)
            for key in ('recv_decode_ms', 'engine_sync_ms', 'update_cameras_ms', 'app_update_ms',
                        'pose_error_ms', 'capture_isaac_rgb_ms', 'jpeg_ms', 'preview_send_ms',
                        'dataset_send_ms', 'total_ms'):
                self.assertGreaterEqual(row['timings_ms'][key], 0.)
            self.assertEqual(row['dataset_send_done_unix_s'] is None, fail_dataset)

    def test_real_loop_packet_and_stage_contract(self):
        self.run_real_loop()

    def test_real_loop_records_send_failure_without_swallowing_it(self):
        self.run_real_loop(fail_dataset=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
