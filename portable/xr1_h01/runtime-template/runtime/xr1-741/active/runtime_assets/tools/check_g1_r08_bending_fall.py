"""CPU-only R08 bending regressions against production MuJoCo scoring paths.

No DDS, SONIC process, live simulator or collector is started. Controlled
contacts establish scoring behavior rather than a robot benchmark result.
"""
import math
from pathlib import Path
import sys
import unittest

import mujoco
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent),
               '/home/wbc/projects/humanoidbench']
from check_g1_o04_terminal_freeze import scoring_fixture
from check_g1_scoring_observer import sample, set_free, toy
from g1_humanoidbench_bridge import SonicAdapter
from g1_scoring_observer import SceneScoringObserver
from g1_task_scoring import load_thresholds


XML = '''<mujoco><worldbody>
 <geom name="floor" type="plane" size="4 4 .1"/>
 <body name="basket" pos="2 2 .0999"><freejoint name="basket_free"/>
  <geom name="basket_shell" type="box" size=".12 .10 .10" mass=".4"/>
  <site name="basket_grasp" pos="0 -.10 0"/>
 </body>
 <body name="destination" pos="2 3 .6"><geom type="box" size=".3 .3 .1"/></body>
 <body name="g1_pelvis" pos="3.5 3.5 .8"/>
 <body name="g1_right_hand_palm_link" pos="2 1.8801 .0999">
  <geom type="box" size=".06 .02 .02"/>
 </body>
</worldbody></mujoco>'''

FAILED_HEIGHT = .7104204688
FAILED_UP_COS = .6497575214
INITIAL_BASKET_Z = .0999


def fixture(task='R08'):
    objects = ['basket'] if task == 'R08' else ['basket', 'destination']
    env = toy(XML, task, objects)
    env.scene = 'retail'
    return env


def pelvis_pose(env, height, up_cos):
    """Update genuine MuJoCo body transforms, without advancing physics."""
    body = env.model.body('g1_pelvis').id
    half_angle = math.acos(up_cos) / 2
    env.model.body_pos[body, 2] = height
    env.model.body_quat[body] = [math.cos(half_angle), 0, math.sin(half_angle), 0]
    mujoco.mj_forward(env.model, env.data)


def adapter(env):
    # check() needs only physics state, pelvis identity and the same task config
    # loaded by __init__; bypassing motor/DDS setup keeps this a CPU regression.
    result = SonicAdapter.__new__(SonicAdapter)
    result.env, result.model, result.data = env, env.model, env.data
    result.pelvis = env.model.body('g1_pelvis').id
    result.fall_thresholds = load_thresholds(task_id=env.task['id'])['values']
    return result


def held_basket(env, lift, *, horizontal=0., touching=True):
    position = (2 + horizontal, 2, INITIAL_BASKET_Z + lift)
    hand = env.model.body('g1_right_hand_palm_link').id
    env.model.body_pos[hand] = (position[0], 1.8801, position[2]) if touching else (3.5, 3.5, 1)
    set_free(env, 'basket', position)


def has_fall(snapshot):
    return any(row['code'] == 'fall' for row in snapshot['fatal_events'])


class R08BendingFallTests(unittest.TestCase):
    def assert_fall_paths(self, task, height, up_cos, expected):
        env = fixture(task)
        observer = SceneScoringObserver(env).start()
        guard = adapter(env)
        pelvis_pose(env, height, up_cos)
        result = sample(observer, .05)
        self.assertEqual(has_fall(result), expected, result['fatal_events'])
        if expected:
            with self.assertRaisesRegex(RuntimeError, 'lost balance'):
                guard.check()
        else:
            guard.check()

    def test_logged_failed_pose_and_deep_bending_are_allowed(self):
        self.assert_fall_paths('R08', FAILED_HEIGHT, FAILED_UP_COS, False)
        for degrees, height in ((60, .710), (70, .30), (75, .21)):
            with self.subTest(degrees=degrees, height=height):
                self.assert_fall_paths('R08', height, math.cos(math.radians(degrees)), False)

    def test_real_falls_remain_fatal_in_both_paths(self):
        for height, up_cos in ((.199, 1.), (.710, .199), (.10, -.5)):
            with self.subTest(height=height, up_cos=up_cos):
                self.assert_fall_paths('R08', height, up_cos, True)
        self.assert_fall_paths('R08', .201, .201, False)

    def test_other_tasks_keep_default_fall_limits(self):
        for task in ('R01', 'R03', 'R09'):
            with self.subTest(task=task):
                values = load_thresholds(task_id=task)['values']
                self.assertEqual((values['fall_pelvis_m'], values['fall_up_cos']), (.35, .65))
                self.assert_fall_paths(task, FAILED_HEIGHT, FAILED_UP_COS, True)

    def test_runtime_allows_bending_but_still_terminates_a_real_fall(self):
        env = fixture()
        with scoring_fixture(env) as runtime:
            runtime.start()
            pelvis_pose(env, .30, math.cos(math.radians(70)))
            env.data.time = .05
            runtime.capture_step()
            runtime.tick(force=True)
            self.assertFalse(runtime.finished)
            self.assertFalse(has_fall(runtime.snapshot()))
            pelvis_pose(env, .199, 1.)
            env.data.time = .10
            runtime.capture_step()
            runtime.tick(force=True)
            self.assertTrue(runtime.finished)
            self.assertTrue(has_fall(runtime.snapshot()))

    def test_basket_still_needs_vertical_lift_real_contact_and_one_second(self):
        env = fixture()
        observer = SceneScoringObserver(env).start()
        self.assertEqual((observer.thresholds['fall_pelvis_m'], observer.thresholds['fall_up_cos']), (.2, .2))
        self.assertEqual((observer.thresholds['lift_m'], observer.thresholds['grasp_hold_s'],
                          observer.thresholds['hold_s']), (.04, .15, 1.))
        pelvis_pose(env, .30, math.cos(math.radians(70)))
        held_basket(env, .06)
        first = sample(observer, .05)
        acquisition = first['phases']['R08-02']['evidence']
        self.assertTrue(acquisition['current'], acquisition)
        self.assertTrue(acquisition['no_environment_support'], acquisition)
        self.assertEqual(acquisition['handle_sides'], ['right'])
        self.assertEqual(acquisition['required_lift_m'], .04)
        self.assertEqual(acquisition['required_hold_seconds'], .15)
        self.assertEqual(first['phases']['R08-03']['evidence']['required_hold_seconds'], 1.)
        self.assertFalse(first['phases']['R08-02']['complete'])
        self.assertTrue(sample(observer, .25)['phases']['R08-02']['complete'])
        self.assertFalse(sample(observer, .95)['terminal'])
        result = sample(observer, 1.15)
        self.assertTrue(result['terminal'], result['terminal_evidence'])
        self.assertFalse(has_fall(result))

    def test_insufficient_lift_horizontal_motion_or_missing_contact_cannot_finish(self):
        for label, lift, horizontal, touching in (
                ('floor', 0., 0., True), ('short_lift', .02, 0., True),
                ('horizontal_only', 0., .30, True), ('no_hand', .06, 0., False)):
            with self.subTest(case=label):
                env = fixture()
                observer = SceneScoringObserver(env).start()
                pelvis_pose(env, .30, math.cos(math.radians(70)))
                held_basket(env, lift, horizontal=horizontal, touching=touching)
                for at in np.arange(.05, 1.30, .05):
                    result = sample(observer, float(at))
                self.assertFalse(result['terminal'], result['terminal_evidence'])
                self.assertFalse(result['phases']['R08-02']['complete'])
                self.assertFalse(has_fall(result))


if __name__ == '__main__':
    unittest.main(verbosity=2)
