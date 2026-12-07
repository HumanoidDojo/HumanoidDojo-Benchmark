"""Deterministic camera recovery checks without GUI, DDS, sockets, or PICO.

The real CaptureStream.sample runs against an in-memory renderer and queue.
Cadence figures are simulated 50 Hz scheduling checks, not GPU benchmarks.
"""
import queue
from types import SimpleNamespace
import unittest

import numpy as np

from g1_capture_stream import CaptureStream
from g1_sonic_demo import should_capture_live, should_render_live


STATE_FIELDS = ('qpos', 'qvel', 'ctrl', 'qacc_warmstart')
VIEWS = {'ego_view': 'robot0_head', 'left_wrist': 'robot0_left_eye_in_hand',
         'right_wrist': 'robot0_eye_in_hand'}


class FakeTactile:
    def __init__(self, data):
        self.data = data
        self.calls = 0

    def sample(self):
        self.calls += 1
        return dict(source='mujoco_contact', source_unix_s=1700000000.+self.data.time,
                    sim_time_s=self.data.time, sequence=self.calls)


class FakeRenderer:
    def __init__(self):
        self.draws = []
        self.current = None

    def update_scene(self, data, *, camera, scene_option):
        self.current = dict(camera=camera, sim_time_s=data.time,
                            state={key: getattr(data, key).copy() for key in STATE_FIELDS})

    def render(self):
        self.draws.append(self.current)
        # Each real draw produces a fresh array. Different view/time tokens
        # make an old image reused with a new timestamp detectable.
        image = np.zeros((2, 3, 3), dtype=np.uint8)
        image[..., 0] = list(VIEWS.values()).index(self.current['camera'])+1
        image[..., 1] = round(self.current['sim_time_s']*50) % 256
        return image


def capture_fixture(fps=50, *, last_image=0.):
    stream = CaptureStream.__new__(CaptureStream)
    stream.data = SimpleNamespace(time=0., **{
        key: np.arange(4, dtype=float)+index for index, key in enumerate(STATE_FIELDS)})
    # Rendering/sampling must never write physical state, including controls.
    for key in STATE_FIELDS:
        getattr(stream.data, key).flags.writeable = False
    stream.tactile = FakeTactile(stream.data)
    stream.process = SimpleNamespace(poll=lambda: None)
    stream.error = None
    stream.renderer = FakeRenderer() if fps else None
    stream.scene_option = object()
    stream.camera_fps = fps
    stream.camera_views = dict(VIEWS)
    stream.camera_metadata = {view: {'mujoco_camera': name} for view, name in VIEWS.items()}
    stream.pending = queue.Queue(maxsize=2)
    stream.dropped = 0
    stream.last_image = last_image
    stream.camera_frames = 0
    stream.camera_budget_skips = 0
    stream.camera_max_interval_sim_s = 0.
    stream.camera_recovery_frames = 0
    stream.latest_images = {}
    stream.simulation_epoch = 'capture-schedule-test'
    stream.simulation_state = 'running'
    stream.teleop_required = True
    stream.benchmark_provider = lambda: {'status': 'RUNNING', 'stage_index': 1}
    return stream


class CaptureScheduleTests(unittest.TestCase):
    def sample(self, stream, *, allow_camera):
        before = {key: getattr(stream.data, key).copy() for key in STATE_FIELDS}
        before_time = stream.data.time
        rendered = stream.sample(allow_camera=allow_camera)
        self.assertIs(type(rendered), bool)
        self.assertEqual(stream.data.time, before_time)
        for key, value in before.items():
            np.testing.assert_array_equal(getattr(stream.data, key), value)
        return rendered

    def schedule(self, lag, fps=50, steps=500, *, with_viewer=False):
        stream = capture_fixture(fps)
        images, draws, recovery = [], [], []
        last_draw = 0.
        for step in range(1, steps+1):
            stream.data.time = step*.02
            allow = should_capture_live(stream.data.time, stream.last_image, lag)
            rendered = self.sample(stream, allow_camera=allow)
            packet, rgb = stream.pending.get_nowait()
            self.assertEqual(packet['sim_time_s'], stream.data.time)
            if rendered:
                images.append(stream.data.time)
                self.assertEqual(set(rgb), set(VIEWS))
                self.assertEqual(packet['image_unix_s'], packet['source_unix_s'])
            else:
                self.assertEqual(rgb, {})
                self.assertNotIn('image_unix_s', packet)
            recovered = bool(rendered and lag >= .020)
            if recovered:
                recovery.append(step)
                stream.camera_recovery_frames += 1
            if with_viewer:
                now = stream.data.time+lag
                draw = not recovered and should_render_live(now, last_draw, lag)
                self.assertFalse(recovered and draw)
                if draw:
                    draws.append(step)
                    last_draw = now
        self.assertEqual(stream.tactile.calls, steps)
        self.assertEqual(stream.camera_frames, len(images))
        self.assertEqual(stream.dropped, 0)
        return stream, images, draws, recovery

    def test_normal_budget_preserves_requested_50_hz(self):
        for lag in (-.01, 0., .019999):
            with self.subTest(lag=lag):
                stream, images, _, recovery = self.schedule(lag)
                self.assertEqual(len(images), 500)
                self.assertEqual(stream.camera_budget_skips, 0)
                self.assertEqual(recovery, [])
                self.assertAlmostEqual(stream.camera_max_interval_sim_s, .02)

    def test_persistent_moderate_lag_recovers_25_hz(self):
        for lag in (.020, .040, .079):
            with self.subTest(lag=lag):
                stream, images, _, recovery = self.schedule(lag)
                self.assertEqual(len(images), 250)
                self.assertEqual(len(recovery), 250)
                self.assertEqual(stream.camera_budget_skips, 250)
                self.assertLessEqual(max(np.diff([0.]+images)), .040000001)
                self.assertAlmostEqual(stream.camera_max_interval_sim_s, .04)
                self.assertFalse(lag < .020, 'Old one-condition budget starved all these cases')

    def test_heavy_lag_recovers_10_hz_but_stops_at_180_ms(self):
        for lag in (.080, .120, .179):
            with self.subTest(lag=lag):
                stream, images, _, recovery = self.schedule(lag)
                self.assertEqual(len(images), 100)
                self.assertEqual(len(recovery), 100)
                self.assertLessEqual(max(np.diff([0.]+images)), .100000001)
                self.assertAlmostEqual(stream.camera_max_interval_sim_s, .1)
        for lag in (.180, .200, .250, .300):
            with self.subTest(lag=lag):
                stream, images, _, _ = self.schedule(lag)
                self.assertEqual(images, [])
                self.assertEqual(stream.last_image, 0.)
                self.assertEqual(stream.latest_images, {})
                self.assertFalse(should_capture_live(1000., -1e9, lag))

    def test_age_and_lag_boundaries(self):
        self.assertTrue(should_capture_live(.001, 0., .019999))
        self.assertFalse(should_capture_live(.039, 0., .020))
        self.assertTrue(should_capture_live(.04, 0., .020))
        self.assertTrue(should_capture_live(.04, 0., .079999))
        self.assertFalse(should_capture_live(.099, 0., .080))
        self.assertTrue(should_capture_live(.1, 0., .080))
        self.assertTrue(should_capture_live(.1, 0., .179999))
        self.assertFalse(should_capture_live(1., 0., .180))

    def test_user_low_fps_and_disabled_camera_are_respected(self):
        for fps in (0, 5, 10):
            for lag in (0., .040, .120):
                with self.subTest(fps=fps, lag=lag):
                    stream, images, _, _ = self.schedule(lag, fps)
                    self.assertEqual(len(images), fps*10)
                    if not fps:
                        self.assertIsNone(stream.renderer)
                        self.assertEqual(stream.camera_budget_skips, 0)
                    else:
                        self.assertGreaterEqual(min(np.diff([0.]+images)), 1./fps-1e-8)

    def test_three_views_share_real_draw_time_and_unchanged_state(self):
        stream = capture_fixture(last_image=-1e9)
        stream.data.time = .42
        self.assertIs(self.sample(stream, allow_camera=True), True)
        packet, images = stream.pending.get_nowait()
        self.assertEqual(set(images), set(VIEWS))
        self.assertIs(images, stream.latest_images)
        self.assertEqual(stream.last_image, .42)
        self.assertEqual(packet['sim_time_s'], .42)
        self.assertEqual(packet['image_unix_s'], packet['source_unix_s'])
        self.assertEqual(packet['simulation_epoch'], stream.simulation_epoch)
        self.assertEqual(packet['simulation_state'], 'running')
        self.assertEqual(packet['benchmark'], {'status': 'RUNNING', 'stage_index': 1})
        self.assertEqual(packet['camera_metadata'], stream.camera_metadata)
        self.assertEqual(len(stream.renderer.draws), 3)
        for view, draw in zip(VIEWS, stream.renderer.draws):
            self.assertEqual(draw['camera'], VIEWS[view])
            self.assertEqual(draw['sim_time_s'], packet['sim_time_s'])
            for key in STATE_FIELDS:
                np.testing.assert_array_equal(draw['state'][key], getattr(stream.data, key))
        old = {view: image.copy() for view, image in images.items()}
        stream.data.time = .44
        self.assertIs(self.sample(stream, allow_camera=True), True)
        next_packet, next_images = stream.pending.get_nowait()
        self.assertGreater(next_packet['image_unix_s'], packet['image_unix_s'])
        for view in VIEWS:
            self.assertIsNot(images[view], next_images[view])
            np.testing.assert_array_equal(images[view], old[view])
            self.assertFalse(np.array_equal(images[view], next_images[view]))
        self.assertAlmostEqual(stream.camera_max_interval_sim_s, .02)

    def test_not_due_or_not_allowed_keeps_old_images_without_new_image_timestamp(self):
        stream = capture_fixture(10)
        stream.data.time = .1
        self.assertIs(self.sample(stream, allow_camera=True), True)
        stream.pending.get_nowait()
        original = stream.latest_images
        for sim_time, allow in ((.12, True), (.20, False), (.30, False)):
            stream.data.time = sim_time
            self.assertIs(self.sample(stream, allow_camera=allow), False)
            packet, images = stream.pending.get_nowait()
            self.assertEqual(images, {})
            self.assertNotIn('image_unix_s', packet)
            self.assertNotIn('camera_metadata', packet)
            self.assertEqual(packet['sim_time_s'], sim_time)
            self.assertIs(stream.latest_images, original)
            self.assertEqual(stream.last_image, .1)
            self.assertEqual(stream.camera_frames, 1)
            self.assertEqual(stream.camera_max_interval_sim_s, 0.)
        self.assertEqual(len(stream.renderer.draws), 3)
        self.assertEqual(stream.camera_budget_skips, 2)
        self.assertEqual(stream.tactile.calls, 4)

    def test_queue_full_drops_packet_but_reports_real_render(self):
        stream = capture_fixture()
        stream.pending = queue.Queue(maxsize=1)
        pending_item = ('previous packet', {})
        stream.pending.put_nowait(pending_item)
        stream.data.time = .04
        self.assertIs(self.sample(stream, allow_camera=True), True)
        self.assertEqual(stream.dropped, 1)
        self.assertEqual(stream.camera_frames, 1)
        self.assertEqual(stream.last_image, .04)
        self.assertEqual(len(stream.renderer.draws), 3)
        latest = stream.latest_images
        stream.data.time = .06
        self.assertIs(self.sample(stream, allow_camera=False), False)
        self.assertEqual(stream.dropped, 2)
        self.assertEqual(stream.camera_frames, 1)
        self.assertEqual(stream.camera_budget_skips, 1)
        self.assertIs(stream.latest_images, latest)
        self.assertEqual(stream.last_image, .04)
        self.assertIs(stream.pending.get_nowait(), pending_item)

    def test_camera_recovery_and_main_viewer_both_make_progress(self):
        for lag, expected_camera, minimum_viewer in (
                (.020, 250, 240), (.040, 250, 240), (.079, 250, 240),
                (.080, 100, 90), (.120, 100, 90), (.179, 100, 90)):
            with self.subTest(lag=lag):
                stream, images, draws, recovery = self.schedule(lag, with_viewer=True)
                self.assertEqual(len(images), expected_camera)
                self.assertGreaterEqual(len(draws), minimum_viewer)
                self.assertTrue(set(draws).isdisjoint(recovery))
                self.assertEqual(stream.camera_recovery_frames, expected_camera)
                self.assertLessEqual(max(np.diff([0]+draws))* .02, .120000001)

    def test_diagnostics_distinguish_draws_drops_and_missing_image_age(self):
        stream = capture_fixture()
        self.assertIsNone(stream.diagnostics()['latest_image_age_sim_s'])
        self.assertEqual(stream.diagnostics()['rendered_groups'], 0)
        for sim_time, allow in ((.04, True), (.06, False), (.14, True), (.17, False)):
            stream.data.time = sim_time
            self.sample(stream, allow_camera=allow)
            stream.pending.get_nowait()
        stream.camera_recovery_frames = 1  # Counted by the launcher after a recovery draw.
        info = stream.diagnostics()
        self.assertEqual(info['requested_fps'], 50)
        self.assertEqual(info['rendered_groups'], 2)
        self.assertEqual(info['budget_skips'], 2)
        self.assertEqual(info['recovery_groups'], 1)
        self.assertEqual(info['queue_drops'], 0)
        self.assertAlmostEqual(info['max_interval_sim_s'], .1)
        self.assertAlmostEqual(info['latest_image_age_sim_s'], .03)
        self.assertEqual(stream.diagnostics(), info, 'Reading counters must not change them')

    def test_synthetic_render_cost_shares_budget_and_preserves_overload_stop(self):
        # A deterministic workload model, NOT a measurement of GPU/SONIC
        # performance. The synthetic wall clock advances by explicit costs;
        # the capture/viewer decisions use the real production predicates.
        def workload(physics_cost, *, fps=50, viewer=True, steps=1000):
            stream = capture_fixture(fps)
            wall = last_draw = max_lag = 0.
            draws = recovered = samples = 0
            stopped = False
            for step in range(1, steps+1):
                sim_time = step*.02
                stream.data.time = sim_time
                wall = max(wall+physics_cost, sim_time)
                capture_lag = wall-sim_time
                rendered = self.sample(stream, allow_camera=should_capture_live(
                    sim_time, stream.last_image, capture_lag))
                stream.pending.get_nowait()
                samples += 1
                recovery = bool(rendered and capture_lag >= .020)
                recovered += recovery
                if rendered:
                    wall += .006  # One full three-camera group.
                max_lag = max(max_lag, wall-sim_time)
                if wall-sim_time > .25:
                    stopped = True
                    break
                draw = (viewer and not recovery
                        and should_render_live(wall, last_draw, wall-sim_time))
                self.assertFalse(recovery and draw)
                if draw:
                    last_draw = wall
                    wall += .007
                    draws += 1
                max_lag = max(max_lag, wall-sim_time)
                if wall-sim_time > .25:
                    stopped = True
                    break
            return stream, dict(stopped=stopped, samples=samples, draws=draws,
                                recovery=recovered, max_lag=max_lag)

        for physics_cost in (.012, .018):
            with self.subTest(physics_cost=physics_cost):
                stream, result = workload(physics_cost)
                self.assertFalse(result['stopped'])
                self.assertEqual(result['samples'], 1000)
                self.assertGreater(stream.camera_budget_skips, 0)
                if physics_cost == .018:
                    self.assertGreater(result['recovery'], 0)
                self.assertGreater(result['draws'], 0)
                self.assertGreater(stream.camera_frames, 0)
                self.assertLess(stream.camera_frames, 1000)
                self.assertLessEqual(result['max_lag'], .25)
        # Rendering is fully absent here. Recovery must not bypass the guard
        # when physics itself cannot keep pace with a 20 ms control period.
        stream, result = workload(.030, fps=0, viewer=False)
        self.assertTrue(result['stopped'])
        self.assertLess(result['samples'], 1000)
        self.assertGreater(result['max_lag'], .25)
        self.assertEqual(stream.camera_frames, 0)
        self.assertEqual(result['draws'], 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
