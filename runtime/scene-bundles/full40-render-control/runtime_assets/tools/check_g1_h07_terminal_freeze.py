"""Real MuJoCo door contacts plus scoring/freeze state-machine regressions.

Door poses are controlled fixtures, not a robot-executed opening benchmark.
"""
import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_g1_scoring_observer import toy, sample
from check_g1_scoring_runtime import FixtureQualityObserver
from g1_scoring_observer import SceneScoringObserver
from g1_scoring_runtime import ScoringRuntime, terminal_review_ready
from g1_humanoidbench_teleop import hold_completed_scene
from g1_sonic_demo import SceneReset

XML = '''<mujoco><worldbody><geom type="plane" size="4 4 .1"/>
 <body name="door"><joint type="hinge"/><geom type="box" pos=".5 0 .9" size=".5 .03 .9"/></body>
 <body name="g1_pelvis" pos="2 2 .8"/>
 <body name="g1_left_hand_palm_link" pos="2 2 .8"><geom type="box" size=".04 .04 .04"/></body>
 </worldbody></mujoco>'''


def fixture():
    env = toy(XML, 'H07', ['door'])
    env.scene = 'reference_apartment'
    return env


def open_door(env, *, touch):
    env.data.qpos[0] = 1.45
    mujoco.mj_forward(env.model, env.data)
    if touch:
        door = env.model.body('door').id
        env.model.body_pos[env.model.body('g1_left_hand_palm_link').id] = (
            env.data.xpos[door]+env.data.xmat[door].reshape(3, 3)@np.array([.75, -.06, .9]))
        mujoco.mj_forward(env.model, env.data)


class H07FreezeTests(unittest.TestCase):
    def test_handleless_door_body_contact_completes_and_freezes(self):
        env = fixture()
        with tempfile.TemporaryDirectory() as out, patch('g1_motion_quality_observer.MotionQualityObserver', FixtureQualityObserver):
            runtime = ScoringRuntime(env, out)
            runtime.start()
            open_door(env, touch=True)
            for tick in range(1, 90):
                env.data.time = tick*.02
                runtime.capture_step()
                runtime.tick(force=True)
                if runtime.finished:
                    break
            result = runtime.snapshot()
            self.assertTrue(runtime.finished)
            self.assertTrue(result['terminal'])
            self.assertEqual(result['finish_reason'], 'completed')
            self.assertNotEqual(result['status'], 'record_review')
            self.assertIsNone(result['official_score'])
            phases = {p['id']: p for p in result['phases']}
            self.assertTrue(phases['H07-01']['complete'])
            self.assertTrue(all(p['complete'] for p in phases.values()))
            self.assertTrue(phases['H07-02']['evidence']['hand_contact_observed'])
            self.assertEqual(phases['H07-02']['evidence']['control_basis'], 'door_body_hand_contact')
            self.assertFalse(phases['H07-01']['evidence']['handle_sides'])
            runtime.mark_execution_frozen()
            self.assertTrue(runtime.snapshot()['execution_frozen'])
            frozen_time = env.data.time
            calls = []
            def pump(status):
                calls.append(status)
                if len(calls) == 3:
                    raise SceneReset()
            with self.assertRaises(SceneReset):
                hold_completed_scene(pump, runtime, sleep=lambda _: None)
            self.assertEqual(env.data.time, frozen_time)

    def test_open_without_door_hand_contact_does_not_complete(self):
        env = fixture()
        with tempfile.TemporaryDirectory() as out, patch('g1_motion_quality_observer.MotionQualityObserver', FixtureQualityObserver):
            runtime = ScoringRuntime(env, out)
            runtime.start()
            open_door(env, touch=False)
            for tick in range(1, 90):
                env.data.time = tick*.02
                runtime.capture_step()
                runtime.tick(force=True)
            self.assertTrue(runtime.snapshot()['terminal'])
            self.assertFalse(runtime.finished)
            runtime.finish('user_stop')

    def test_moving_door_and_short_hold_are_not_stable_terminal(self):
        env = fixture()
        observer = SceneScoringObserver(env, dict(sample_hz=100, hold_s=.05)).start()
        open_door(env, touch=True)
        env.data.qvel[0] = 1.
        mujoco.mj_forward(env.model, env.data)
        for tick in range(10):
            result = sample(observer, tick*.01)
        self.assertFalse(result['terminal'])
        env.data.qvel[:] = 0
        mujoco.mj_forward(env.model, env.data)
        self.assertFalse(sample(observer, .1)['terminal'])
        for tick in range(11, 18):
            result = sample(observer, tick*.01)
        self.assertTrue(result['terminal'])

    def test_h02_review_behavior_and_validity_guards_remain(self):
        snapshot = dict(task_id='H02', execution_valid=True, constraints_ok=True,
            terminated=False, terminal=True, terminal_available=True, unavailable=[],
            phases=[dict(id='H02-01', complete=True), dict(id='H02-02', complete=False),
                    dict(id='H02-03', complete=True)])
        self.assertTrue(terminal_review_ready(snapshot))
        for key, value in [('execution_valid', False), ('constraints_ok', False), ('terminated', True),
                           ('unavailable', [dict(required=True)])]:
            bad = copy.deepcopy(snapshot); bad[key] = value
            self.assertFalse(terminal_review_ready(bad))

    def test_h03_proven_deposit_freezes_missing_history_without_credit(self):
        from check_g1_scoring_runtime import FixtureObserver, make_runtime
        with tempfile.TemporaryDirectory() as out, \
                patch('g1_scoring_observer.SceneScoringObserver', FixtureObserver), \
                patch('g1_motion_quality_observer.MotionQualityObserver', FixtureQualityObserver):
            env, panel, runtime = make_runtime(Path(out), task='H03', defer_sealing=True)
            runtime.start()
            env.data.time = 2.
            env.template['terminal'] = True
            env.template['terminal_available'] = True
            env.template['phases']['H03-01']['complete'] = True
            env.template['phases']['H03-03']['complete'] = True
            runtime.tick(force=True)
            self.assertTrue(runtime.finished)
            result = runtime.snapshot()
            self.assertEqual(result['finish_reason'], 'terminal_pending_review')
            self.assertEqual(result['status'], 'record_review')
            self.assertFalse(result['phases'][1]['complete'])
            self.assertIsNone(result['official_score'])
            runtime.mark_execution_frozen()
            self.assertTrue(runtime.snapshot()['execution_frozen'])
            runtime.finalize()

    def test_h03_review_never_bypasses_grip_or_unproven_deposit(self):
        snapshot = dict(task_id='H03', execution_valid=True, constraints_ok=True,
            terminated=False, terminal=True, terminal_available=True, unavailable=[],
            phases=[dict(id='H03-01', complete=True), dict(id='H03-02', complete=False),
                    dict(id='H03-03', complete=True)])
        self.assertTrue(terminal_review_ready(snapshot))
        for key, value in [('execution_valid', False), ('constraints_ok', False),
                           ('terminated', True), ('terminal', False), ('terminal_available', False),
                           ('unavailable', [dict(required=True)])]:
            bad = copy.deepcopy(snapshot); bad[key] = value
            self.assertFalse(terminal_review_ready(bad))
        for index in (0, 2):
            bad = copy.deepcopy(snapshot); bad['phases'][index]['complete'] = False
            self.assertFalse(terminal_review_ready(bad))


if __name__ == '__main__':
    unittest.main()
