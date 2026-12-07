"""I09 loaded-cart arrival regressions using genuine MuJoCo toy contacts.

The task observer and scoring runtime are production code. Poses are constructed
to isolate success predicates; this is not execution by a robot policy. Only the
quality observer is synthetic, so these checks make no motion-quality claim.
No DDS, viewer, renderer, controller or live capture process is started.
"""
from pathlib import Path
import sys
import unittest

import mujoco
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), '/home/wbc/projects/humanoidbench']
from check_g1_o04_terminal_freeze import scoring_fixture
from check_g1_scoring_observer import toy, sample, set_free
from g1_humanoidbench_teleop import hold_completed_scene
from g1_scoring_observer import SceneScoringObserver
from g1_sonic_demo import SceneReset


OBJECTS = ['F13', 'F14', 'F15', 'F12', 'F05']
CONTACT_BODY = 'g1_right_hand_palm_link'
XML = '''<mujoco><worldbody><geom type="plane" size="4 4 .1"/>
 <body name="F05" pos="1 1.5 0"><freejoint/>
  <geom name="lower_deck" pos="0 0 .12" type="box" size=".32 .30 .02" mass="4"/>
  <geom name="upper_deck" pos="0 0 .60" type="box" size=".30 .28 .02" mass="3"/>
  <site name="cart_grasp" pos="0 .6 1"/>
 </body>
 <body name="F12" pos="1 1.5 .6399"><freejoint/>
  <geom name="basket_bottom" type="box" size=".20 .18 .02" mass=".4"/>
  <geom name="basket_left" pos="0 -.19 .10" type="box" size=".21 .01 .10" mass=".02"/>
  <geom name="basket_right" pos="0 .19 .10" type="box" size=".21 .01 .10" mass=".02"/>
  <geom name="basket_front" pos="-.21 0 .10" type="box" size=".01 .18 .10" mass=".02"/>
  <geom name="basket_back" pos=".21 0 .10" type="box" size=".01 .18 .10" mass=".02"/>
 </body>
 <body name="F13" pos=".90 1.44 .6898"><freejoint/>
  <geom type="box" size=".03 .03 .03" mass=".05"/></body>
 <body name="F14" pos="1 1.5 .6898"><freejoint/>
  <geom type="box" size=".03 .03 .03" mass=".05"/></body>
 <body name="F15" pos="1.10 1.56 .6898"><freejoint/>
  <geom type="box" size=".03 .03 .03" mass=".05"/></body>
 <body name="g1_pelvis" pos="3.5 3.5 .8"/>
 <body name="g1_right_hand_palm_link" pos=".671 1.5 .60">
  <geom type="box" size=".03 .04 .03"/>
 </body>
 </worldbody></mujoco>'''


def fixture(*, task='I09', contact_body=CONTACT_BODY, touch=True, goal=(2., 1.5)):
    xml = XML.replace(CONTACT_BODY, contact_body)
    objects = OBJECTS if task == 'I09' else ['F05']
    env = toy(xml, task, objects,
              catalog={'movable': [{'id': 'F05', 'handle_site': 'cart_grasp'}]},
              goals={'push': {'F05': {'position_xy': list(goal)}}})
    env.scene = 'factory'
    if not touch:
        move_contact(env, (3.5, 3.5, 1.), contact_body)
    return env


def move_contact(env, xyz, body=CONTACT_BODY):
    env.model.body_pos[env.model.body(body).id] = xyz
    mujoco.mj_forward(env.model, env.data)


def move_loaded_cart(env, xy, *, basket_height=None, missing_part=None):
    """Translate the intact load without editing observer evidence or history."""
    delta = np.asarray(xy) - env.data.xpos[env.model.body('F05').id, :2]
    for name in OBJECTS:
        bid = env.model.body(name).id
        adr = int(env.model.jnt_qposadr[env.model.body_jntadr[bid]])
        env.data.qpos[adr:adr+2] += delta
    if basket_height is not None:
        dz = basket_height - env.data.xpos[env.model.body('F12').id, 2]
        for name in OBJECTS[:4]:
            bid = env.model.body(name).id
            adr = int(env.model.jnt_qposadr[env.model.body_jntadr[bid]])
            env.data.qpos[adr+2] += dz
    env.data.qvel[:] = 0
    mujoco.mj_forward(env.model, env.data)
    if missing_part is not None:
        set_free(env, missing_part, (3., 3., .7))


def tick(runtime, at):
    runtime.env.data.time = float(at)
    runtime.capture_step()
    runtime.tick(force=True)
    return runtime.snapshot()


class I09PushFreezeTests(unittest.TestCase):
    def assert_loaded(self, snapshot):
        for phase in snapshot['phases'][:4]:
            self.assertTrue(phase['complete'], phase)
        self.assertTrue(snapshot['constraints_ok'])
        self.assertTrue(snapshot['execution_valid'])

    def test_hand_or_wrist_on_cart_body_arrival_completes_and_freezes(self):
        for body in (CONTACT_BODY, 'g1_right_wrist_yaw_link'):
            with self.subTest(body=body):
                env = fixture(contact_body=body)
                with scoring_fixture(env) as runtime:
                    runtime.start()
                    initial = tick(runtime, .05)
                    self.assert_loaded(initial)
                    self.assertFalse(runtime.finished)
                    self.assertTrue(runtime.observer._seen['F05']['hand_contact_seen'])
                    self.assertFalse(runtime.observer._seen['F05']['handle_seen'])
                    move_contact(env, (3.5, 3.5, 1.), body)
                    move_loaded_cart(env, (1.81, 1.5))
                    result = tick(runtime, .10)
                    self.assertTrue(runtime.finished)
                    self.assertEqual(result['finish_reason'], 'completed')
                    self.assertTrue(result['terminal'])
                    self.assertTrue(result['success'])
                    self.assertTrue(all(p['complete'] for p in result['phases']))
                    for phase in result['phases'][4:]:
                        evidence = phase['evidence']
                        self.assertTrue(evidence['push_control_observed'])
                        self.assertFalse(evidence['handle_control_observed'])
                        self.assertEqual(evidence['push_control_basis'], 'hand_or_wrist_contact')
                        self.assertAlmostEqual(evidence['target_distance_m'], .19)
                        self.assertEqual(evidence['required_hold_seconds'], 0.)
                    runtime.mark_execution_frozen()
                    self.assertTrue(runtime.snapshot()['execution_frozen'])
                    frozen_at = env.data.time
                    calls = []

                    def pump(status):
                        calls.append(status)
                        if len(calls) == 3:
                            raise SceneReset()

                    with self.assertRaises(SceneReset):
                        hold_completed_scene(pump, runtime, sleep=lambda _: None)
                    self.assertEqual(env.data.time, frozen_at)
                    self.assertEqual(calls, ['benchmark_finished']*3)

    def test_outside_20cm_does_not_finish_then_inside_finishes_immediately(self):
        env = fixture()
        with scoring_fixture(env) as runtime:
            runtime.start()
            tick(runtime, .05)
            move_contact(env, (3.5, 3.5, 1.))
            move_loaded_cart(env, (1.7999, 1.5))
            outside = tick(runtime, .10)
            self.assert_loaded(outside)
            self.assertFalse(outside['terminal'])
            self.assertFalse(runtime.finished)
            self.assertGreater(outside['terminal_evidence']['I09-06']['target_distance_m'], .2)
            move_loaded_cart(env, (1.8001, 1.5))
            inside = tick(runtime, .16)
            self.assertTrue(runtime.finished)
            self.assertEqual(inside['finish_reason'], 'completed')

    def test_moving_arrival_does_not_require_speed_limit_or_dwell(self):
        env = fixture()
        with scoring_fixture(env) as runtime:
            runtime.start()
            tick(runtime, .05)
            move_contact(env, (3.5, 3.5, 1.))
            move_loaded_cart(env, (1.81, 1.5))
            for name in OBJECTS:
                bid = env.model.body(name).id
                adr = int(env.model.jnt_dofadr[env.model.body_jntadr[bid]])
                env.data.qvel[adr] = .7
                env.data.qvel[adr+5] = .8
            mujoco.mj_forward(env.model, env.data)
            result = tick(runtime, .10)
            self.assertTrue(runtime.finished)
            self.assertEqual(result['finish_reason'], 'completed')
            self.assertTrue(result['success'])
            evidence = result['phases'][5]['evidence']
            self.assertGreater(evidence['linear_speed_mps'], runtime.observer.thresholds['linear_speed_mps'])
            self.assertGreater(evidence['angular_speed_rps'], runtime.observer.thresholds['angular_speed_rps'])
            for evidence in result['terminal_evidence'].values():
                self.assertEqual(evidence['required_hold_seconds'], 0.)

    def test_missing_part_lower_tier_or_unsupported_basket_blocks_arrival(self):
        cases = [('missing_part', {'missing_part': 'F15'}),
                 ('lower_tier', {'basket_height': .1599}),
                 ('unsupported', {'basket_height': .6799})]
        for label, options in cases:
            with self.subTest(case=label):
                env = fixture()
                with scoring_fixture(env) as runtime:
                    runtime.start()
                    tick(runtime, .05)
                    move_contact(env, (3.5, 3.5, 1.))
                    move_loaded_cart(env, (1.81, 1.5), **options)
                    result = tick(runtime, .10)
                    self.assertFalse(result['terminal'])
                    self.assertFalse(runtime.finished)
                    self.assertFalse(result['success'])
                    self.assertFalse(result['ready_to_finish'])
                    self.assertFalse(result['phases'][5]['complete'])

    def test_no_hand_contact_does_not_award_push_or_freeze_terminal_only(self):
        env = fixture(touch=False)
        with scoring_fixture(env) as runtime:
            runtime.start()
            move_loaded_cart(env, (1.81, 1.5))
            result = tick(runtime, .05)
            self.assert_loaded(result)
            self.assertTrue(result['terminal'], 'Current placement alone does not prove pushing')
            self.assertFalse(runtime.finished)
            self.assertFalse(result['success'])
            self.assertFalse(result['ready_to_finish'])
            self.assertFalse(result['phases'][4]['complete'])
            self.assertFalse(result['phases'][5]['complete'])
            self.assertFalse(result['phases'][5]['evidence']['push_control_observed'])

    def test_initially_at_goal_still_requires_actual_push_motion(self):
        env = fixture(goal=(1., 1.5))
        with scoring_fixture(env) as runtime:
            runtime.start()
            result = tick(runtime, .05)
            self.assertTrue(result['terminal'])
            self.assertFalse(runtime.finished)
            self.assertFalse(result['ready_to_finish'])
            self.assertEqual(result['phases'][5]['evidence']['displacement_m'], 0.)

    def test_foot_or_shoulder_cannot_supply_hand_push_history(self):
        for body in ('g1_right_ankle_roll_link', 'g1_right_shoulder_pitch_link'):
            with self.subTest(body=body):
                env = fixture(contact_body=body)
                observer = SceneScoringObserver(env).start()
                sample(observer, .05)
                move_contact(env, (3.5, 3.5, 1.), body)
                move_loaded_cart(env, (1.81, 1.5))
                result = sample(observer, .10)
                self.assertFalse(observer._seen['F05']['hand_contact_seen'])
                self.assertFalse(result['phases']['I09-05']['complete'])
                self.assertFalse(result['phases']['I09-06']['complete'])

    def test_i08_keeps_handle_requirement(self):
        env = fixture(task='I08')
        observer = SceneScoringObserver(env).start()
        sample(observer, .05)
        self.assertTrue(observer._seen['F05']['hand_contact_seen'])
        self.assertFalse(observer._seen['F05']['handle_seen'])
        move_contact(env, (3.5, 3.5, 1.))
        move_loaded_cart(env, (1.81, 1.5))
        for at in np.arange(.10, 1.31, .05):
            result = sample(observer, float(at))
        self.assertFalse(result['phases']['I08-02']['complete'])
        self.assertFalse(result['phases']['I08-03']['complete'])
        self.assertEqual(result['phases']['I08-03']['evidence']['push_control_basis'], 'handle_contact')


if __name__ == '__main__':
    unittest.main(verbosity=2)
