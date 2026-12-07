"""R01 freeze gates; synthetic observations test runtime, not robot success."""
import copy
from contextlib import contextmanager
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from check_g1_scoring_runtime import (
    FixtureObserver, FixtureQualityObserver, make_runtime,
)
from g1_humanoidbench_teleop import hold_completed_scene, hold_terminal_result
from g1_scoring_runtime import terminal_review_ready
from g1_sonic_demo import SceneReset


@contextmanager
def fixture(task='R01'):
    with tempfile.TemporaryDirectory() as out, patch(
            'g1_scoring_observer.SceneScoringObserver', FixtureObserver), patch(
            'g1_motion_quality_observer.MotionQualityObserver', FixtureQualityObserver):
        env, panel, runtime = make_runtime(Path(out), task=task)
        env.template['terminal_available'] = True
        try:
            yield env, panel, runtime
        finally:
            runtime.finish('fixture_cleanup')


class R01FreezeTests(unittest.TestCase):
    def test_missing_transport_ends_for_review_and_keeps_scene_frozen(self):
        with fixture() as (env, panel, runtime):
            runtime.start()
            env.template['phases']['R01-01']['complete'] = True
            env.data.time = .2
            runtime.tick(force=True)
            self.assertFalse(runtime.finished)
            env.template['phases']['R01-03']['complete'] = True
            env.template['terminal'] = True
            env.data.time = 1.5
            runtime.tick(force=True)
            result = runtime.snapshot()
            self.assertTrue(runtime.finished)
            self.assertEqual(result['finish_reason'], 'terminal_pending_review')
            self.assertEqual(result['status'], 'record_review')
            self.assertFalse(result['phases'][1]['complete'])
            self.assertIsNone(result['official_score'])
            self.assertTrue(hold_terminal_result(object(), False, runtime))
            runtime.mark_execution_frozen()
            self.assertTrue(runtime.snapshot()['execution_frozen'])
            frozen_time = env.data.time
            samples = runtime.observer.samples
            calls = []

            def pump(status):
                calls.append(status)
                if len(calls) == 3:
                    raise SceneReset()

            with self.assertRaises(SceneReset):
                hold_completed_scene(pump, runtime, sleep=lambda _: None)
            runtime.tick(force=True)
            self.assertEqual(env.data.time, frozen_time)
            self.assertEqual(runtime.observer.samples, samples)
            self.assertEqual(len(calls), 3)

    def test_full_history_still_finishes_normally(self):
        with fixture() as (env, panel, runtime):
            runtime.start()
            for phase in env.template['phases'].values():
                phase['complete'] = True
            env.template['terminal'] = True
            env.data.time = 1.5
            runtime.tick(force=True)
            self.assertTrue(runtime.finished)
            self.assertEqual(runtime.snapshot()['finish_reason'], 'completed')

    def test_review_gate_rejects_missing_goal_pickup_and_invalid_execution(self):
        base = dict(task_id='R01', execution_valid=True, constraints_ok=True,
                    terminated=False, terminal=True, terminal_available=True,
                    unavailable=[], phases=[dict(id='R01-01', complete=True),
                        dict(id='R01-02', complete=False), dict(id='R01-03', complete=True)])
        self.assertTrue(terminal_review_ready(base))
        changes = [dict(execution_valid=False), dict(constraints_ok=False),
                   dict(terminated=True), dict(terminal=False),
                   dict(terminal_available=False),
                   dict(unavailable=[dict(code='missing', required=True)]),
                   dict(task_id='R03')]
        for change in changes:
            with self.subTest(change=change):
                self.assertFalse(terminal_review_ready(dict(base, **change)))
        for index in (0, 2):
            for state in (False, None):
                row = copy.deepcopy(base)
                row['phases'][index]['complete'] = state
                self.assertFalse(terminal_review_ready(row))
        for field in ('execution_valid', 'constraints_ok', 'terminal', 'terminal_available'):
            row = copy.deepcopy(base)
            row.pop(field)
            self.assertFalse(terminal_review_ready(row))

    def test_goal_without_pickup_and_incomplete_deposit_keep_running(self):
        for pickup, deposit, terminal in [(False, True, True), (True, False, False)]:
            with self.subTest(pickup=pickup, deposit=deposit), fixture() as (env, panel, runtime):
                runtime.start()
                env.template['phases']['R01-01']['complete'] = pickup
                env.template['phases']['R01-03']['complete'] = deposit
                env.template['terminal'] = terminal
                env.data.time = 1.5
                runtime.tick(force=True)
                self.assertFalse(runtime.finished)


if __name__ == '__main__':
    unittest.main(verbosity=2)
