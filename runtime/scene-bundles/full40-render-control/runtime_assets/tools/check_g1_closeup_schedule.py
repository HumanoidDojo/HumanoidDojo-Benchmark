"""No-GUI checks of close-up cadence and the production live-loop integration.

The workload simulation executes the actual capture/viewer statements extracted
from g1_sonic_demo.run, with deterministic costs and no DDS/PICO or GL contexts.
Its timing results are model checks, not measurements of hardware performance.
"""
import ast
import copy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import glfw
import numpy as np

from g1_closeup_view import CloseupWindow, can_borrow_main_slot, should_render_closeup
from g1_sonic_demo import should_capture_live, should_render_live
from g1_viewer import G1Viewer


def production_render_fragment():
    source = ast.parse(Path(__file__).with_name('g1_sonic_demo.py').read_text())
    run = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == 'run')
    loop = next(node for node in ast.walk(run) if isinstance(node, ast.For)
                and isinstance(node.target, ast.Name) and node.target.id == 'step'
                and any(isinstance(item, ast.Assign)
                        and any(isinstance(target, ast.Name) and target.id == 'camera_recovered'
                                for target in item.targets) for item in node.body))
    start = next(i for i, node in enumerate(loop.body) if isinstance(node, ast.Assign)
                 and any(isinstance(target, ast.Name) and target.id == 'camera_recovered'
                         for target in node.targets))
    end = next(i for i in range(start, len(loop.body))
               if isinstance(loop.body[i], ast.If)
               and isinstance(loop.body[i].test, ast.Name) and loop.body[i].test.id == 'viewer')
    nodes = copy.deepcopy(loop.body[start:end+1])
    fragment = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    return compile(fragment, '<production capture/viewer integration>', 'exec')


RENDER_FRAGMENT = production_render_fragment()


def simulate(*, physics_cost=.008, camera_cost=.005, main_cost=.004,
             closeup_cost=.003, closeup=True, steps=500, fixed_lag=None,
             reject_closeup=False, failing_closeup=False):
    clock = SimpleNamespace(now=0.)
    clock.monotonic = lambda: clock.now
    controller = SimpleNamespace(data=SimpleNamespace(time=0.))
    history = {key: [] for key in ('camera', 'main', 'closeup', 'borrowed',
                                   'main_steps', 'closeup_steps', 'recovery_steps',
                                   'failed_closeup_steps')}

    class Capture:
        last_image = -1e9
        camera_recovery_frames = 0
        def sample(self, *, allow_camera):
            if allow_camera and controller.data.time-self.last_image >= .02-1e-8:
                history['camera'].append(clock.now)
                self.last_image = controller.data.time
                clock.now += camera_cost
                return True
            return False

    class Closeup:
        last_render = 0.
        enabled = True
        error = None
        def set_visible(self, visible):
            self.enabled = visible
        def sync(self, *, lag, busy, live):
            assert live is True
            if not self.enabled or reject_closeup:
                return False
            if should_render_closeup(clock.now, self.last_render, lag, closeup_cost, busy=busy):
                if failing_closeup:
                    history['failed_closeup_steps'].append(controller.data.time)
                    clock.now += closeup_cost
                    raise RuntimeError('Injected optional close-up error')
                history['closeup'].append(clock.now)
                history['closeup_steps'].append(controller.data.time)
                self.last_render = clock.now
                clock.now += closeup_cost
                return True
            return False

    class Viewer:
        cam = SimpleNamespace(lookat=np.zeros(3))
        closeup_window = Closeup() if closeup else None
        def sync(self, *, render):
            if render:
                history['main'].append(clock.now)
                history['main_steps'].append(controller.data.time)
                clock.now += main_cost
        def sync_closeup(self, **kwargs):
            # Exercise the production borrowing gate and optional-error
            # handling; only its GL window is replaced with a timed fixture.
            drawn = G1Viewer.sync_closeup(self, **kwargs)
            if drawn and kwargs.get('borrow_main_age') is not None:
                history['borrowed'].append(clock.now-closeup_cost)
            return drawn

    namespace = dict(camera_recovered=False, capture=Capture(), viewer=Viewer(), c=controller,
        sonic=SimpleNamespace(wall_anchor=0., sim_anchor=0., teleop=False), time=clock,
        max_lag=0., last_render=0., phase='interactive', state={'position': np.zeros(3)},
        side='right', previous_root=np.zeros(3), previews=None, report={},
        should_capture_live=should_capture_live, should_render_live=should_render_live,
        timed_stage=lambda name, started: None)
    with patch('time.monotonic', clock.monotonic):
        for step in range(1, steps+1):
            controller.data.time = step*.02
            if fixed_lag is None:
                clock.now = max(clock.now+physics_cost, controller.data.time+.001)
            else:
                # Constant-lag fixtures isolate arbitration, not a workload budget.
                clock.now = controller.data.time+fixed_lag
            exec(RENDER_FRAGMENT, namespace)
            if namespace['camera_recovered']:
                history['recovery_steps'].append(controller.data.time)
    return history, namespace['max_lag'], namespace['capture'].camera_recovery_frames


class CloseupScheduleTests(unittest.TestCase):
    def test_nominal_budget_and_boundaries(self):
        self.assertFalse(should_render_closeup(.099, 0., 0., .003))
        self.assertTrue(should_render_closeup(.1, 0., 0., .003))
        self.assertFalse(should_render_closeup(10., 0., 0., .003, busy=True))
        self.assertFalse(should_render_closeup(.199, 0., .02, .003))
        self.assertTrue(should_render_closeup(.2, 0., .02, .003))
        self.assertFalse(should_render_closeup(.499, 0., .05, .003))
        self.assertTrue(should_render_closeup(.5, 0., .05, .003))
        self.assertFalse(should_render_closeup(10., 0., .08, .003))
        self.assertFalse(should_render_closeup(10., 0., .251, .003))

    def test_render_duty_backoff(self):
        self.assertFalse(should_render_closeup(.299, 0., 0., .03))
        self.assertTrue(should_render_closeup(.3, 0., 0., .03))
        self.assertTrue(should_render_closeup(.1-5e-10, 0., 0., .003))

    def test_actual_loop_retains_camera_and_main_priority(self):
        before, _, _ = simulate(closeup=False)
        after, lag, recoveries = simulate()
        self.assertEqual(len(after['camera']), len(before['camera']))
        self.assertEqual(len(after['main']), len(before['main']))
        self.assertGreater(len(after['closeup']), 50)
        self.assertLessEqual(len(after['closeup']), 100)
        self.assertLess(lag, .020)
        self.assertEqual(recoveries, 0)
        self.assertTrue(set(after['closeup']).isdisjoint(after['main']))
        self.assertGreaterEqual(min(np.diff(after['closeup'])), .1-1e-9)

    def test_recovery_work_shares_occasional_main_slots(self):
        # Camera recovery and main occupy all 50 Hz ticks. Borrow at most one
        # recent main slot every 250 ms, without reducing fresh-camera cadence.
        for lag in (.025, .045):
            history, _, recoveries = simulate(fixed_lag=lag, camera_cost=0.,
                                             main_cost=0., closeup_cost=.003)
            self.assertEqual(len(history['camera']), 250)
            self.assertGreaterEqual(len(history['main']), 200)
            self.assertEqual(recoveries, 250)
            self.assertGreater(len(history['closeup']), 25)
            self.assertLessEqual(len(history['closeup']), 40)
            self.assertEqual(len(history['closeup']), len(history['borrowed']))
            self.assertEqual(len(history['main'])+len(history['closeup']), 250)
            self.assertGreaterEqual(min(np.diff(history['borrowed'])), .25-1e-9)
            self.assertLessEqual(max(np.diff(history['main'])), .08+1e-9)
            self.assertTrue(set(history['closeup_steps']).isdisjoint(history['main_steps']))
            self.assertTrue(set(history['closeup_steps']).isdisjoint(history['recovery_steps']))

    def test_borrowing_bounds_preserve_stale_main_and_high_lag(self):
        self.assertTrue(can_borrow_main_slot(.25, .06, 0., .0499))
        self.assertFalse(can_borrow_main_slot(.249, .04, 0., .025))
        self.assertFalse(can_borrow_main_slot(.25, .060001, 0., .025))
        self.assertFalse(can_borrow_main_slot(.25, .04, 0., .05))
        for lag in (.055, .079):
            history, _, _ = simulate(fixed_lag=lag, camera_cost=0., main_cost=0.)
            self.assertEqual(history['borrowed'], [])
            self.assertEqual(len(history['main']), 250)

    def test_unavailable_or_failing_closeup_does_not_drop_main(self):
        reference, _, _ = simulate(closeup=False, fixed_lag=.025, camera_cost=0., main_cost=0.)
        rejected, _, _ = simulate(reject_closeup=True, fixed_lag=.025, camera_cost=0., main_cost=0.)
        self.assertEqual(rejected['main'], reference['main'])
        failed, lag, _ = simulate(failing_closeup=True)
        self.assertEqual(failed['closeup'], [])
        self.assertGreater(len(failed['main']), 200)
        self.assertLess(lag, .020)
        # With no idle slots, the injected failure occurs in the borrowing
        # path. Main rendering must still run after the updated lag check.
        failed_borrow, lag, _ = simulate(failing_closeup=True, fixed_lag=.025,
                                        camera_cost=0., main_cost=0.)
        self.assertEqual(failed_borrow['closeup'], [])
        self.assertTrue(set(failed_borrow['failed_closeup_steps']).issubset(failed_borrow['main_steps']))
        # The 3 ms spent in the failed draw shifts the next 40 ms refresh
        # deadline; one later tick can legitimately miss that exact boundary.
        self.assertGreaterEqual(len(failed_borrow['main']), 249)
        self.assertLess(lag, .050)

    def test_accumulating_work_keeps_protection_in_force(self):
        history, lag, recoveries = simulate(physics_cost=.014, camera_cost=.010,
                                           main_cost=.007, closeup_cost=.006)
        self.assertGreater(recoveries, 0)
        self.assertGreater(len(history['camera']), 0)
        self.assertGreater(len(history['main']), 0)
        self.assertLess(lag, .250)
        with self.assertRaisesRegex(RuntimeError, '250 ms|keep pace'):
            simulate(physics_cost=.022, camera_cost=.010, main_cost=.007,
                     closeup_cost=.006)

    def sync_fixture(self, *, cost, last_cost):
        window = object.__new__(CloseupWindow)
        window.window = object()
        window.enabled = window.follow = True
        window.error = None
        window.max_fps = 10.
        window.cost, window.last_cost = cost, last_cost
        window.last_render = window.last_title = 0.
        window.target_name = 'task_toy'
        window.budget_skips = 0
        window._draw = Mock()
        return window

    def test_single_slow_frame_cools_down_and_recovers(self):
        # A 120 ms outlier should not latch the observer off forever. The
        # smoothed estimate stays inexpensive, but the last frame earns a
        # longer cooldown. Execute the actual sync(), without GL or a window.
        window = self.sync_fixture(cost=.0264, last_cost=.12)
        with patch('g1_closeup_view.glfw.get_window_attrib',
                   side_effect=lambda w, attr: attr == glfw.VISIBLE), \
             patch('g1_closeup_view.glfw.get_framebuffer_size', return_value=(640, 480)), \
             patch('g1_closeup_view.glfw.set_window_title'):
            self.assertFalse(window.sync(now=.5, lag=0., live=True))
            self.assertTrue(window.sync(now=1.2, lag=0., live=True))
        window._draw.assert_called_once_with(1.2)

    def test_frozen_result_can_remeasure_sustained_slow_renderer(self):
        window = self.sync_fixture(cost=.15, last_cost=.15)
        with patch('g1_closeup_view.glfw.get_window_attrib',
                   side_effect=lambda w, attr: attr == glfw.VISIBLE), \
             patch('g1_closeup_view.glfw.get_framebuffer_size', return_value=(640, 480)), \
             patch('g1_closeup_view.glfw.set_window_title') as title:
            self.assertFalse(window.sync(now=3., lag=0., live=True))
            self.assertIn('LOAD PAUSED', title.call_args.args[1])
            self.assertTrue(window.sync(now=3., lag=1., live=False))
        window._draw.assert_called_once_with(3.)


if __name__ == '__main__':
    unittest.main(verbosity=2)
