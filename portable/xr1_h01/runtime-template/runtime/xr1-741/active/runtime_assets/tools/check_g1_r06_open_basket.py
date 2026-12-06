"""CPU-only R09 open-basket regressions using genuine MuJoCo contacts.

The 22 cm product protrudes from a 15 cm basket. Folding its handle must not
turn that valid deposit into a failure; support, release, motion and the
one-second final hold must still be measured by the production observer.
"""
import unittest

import mujoco
import numpy as np

from check_g1_scoring_observer import sample, set_free, toy
from g1_scoring_observer import SceneScoringObserver


XML = '''<mujoco><worldbody><geom name="floor" type="plane" size="5 5 .1"/>
 <body name="R13" pos="2 2 .75">
  <geom name="basket_bottom" type="box" size=".24 .16 .009"/>
  <geom name="basket_right_rim" type="box" pos=".231 0 .0795" size=".009 .16 .0705"/>
  <geom type="box" pos="-.231 0 .0795" size=".009 .16 .0705"/>
  <geom type="box" pos="0 .151 .0795" size=".24 .009 .0705"/>
  <geom type="box" pos="0 -.151 .0795" size=".24 .009 .0705"/>
  <body name="R13_folding_handle" pos="0 0 .15">
   <joint name="R13_folding_handle_joint" type="hinge" axis="1 0 0"/>
   <geom type="capsule" fromto="-.22 0 0 -.22 0 .18" size=".006" mass=".01"/>
   <geom type="capsule" fromto=".22 0 0 .22 0 .18" size=".006" mass=".01"/>
   <geom type="capsule" fromto="-.22 0 .18 .22 0 .18" size=".006" mass=".01"/>
  </body>
 </body>
 <body name="other_basket" pos="3 2 .75"><geom type="box" size=".24 .16 .009"/></body>
 <body name="R11" pos="2 3 1.0"><freejoint name="R11_free"/>
  <geom name="boxed_product" type="box" size=".05 .04 .11" mass=".35"/>
 </body>
 <body name="g1_pelvis" pos="4 4 .8"/>
 <body name="g1_right_hand_palm_link" pos="4 4 1"><geom type="box" size=".03 .03 .03"/></body>
 </worldbody></mujoco>'''

UPRIGHT = (1., 0., 0., 0.)
HORIZONTAL = (2**-.5, 0., 2**-.5, 0.)
UPRIGHT_POSITION = (2., 2., .8689)
HORIZONTAL_POSITION = (2., 2., .8089)


def physical_fixture(task='R09', handle_angle=np.pi/2):
    env = toy(XML, task, ['R11', 'R13'])
    env.scene = 'retail'
    hinge = env.model.joint('R13_folding_handle_joint').id
    env.data.qpos[env.model.jnt_qposadr[hinge]] = handle_angle
    mujoco.mj_forward(env.model, env.data)
    return env, SceneScoringObserver(env).start()


def held_samples(observer, through=1.25):
    result = None
    for tick in range(1, round(through/.05) + 1):
        result = sample(observer, tick*.05)
    return result


class R06OpenBasketTests(unittest.TestCase):
    def test_upright_and_horizontal_products_with_raised_and_folded_handles(self):
        for angle in (0., np.pi/2):
            for position, quat in ((UPRIGHT_POSITION, UPRIGHT),
                                   (HORIZONTAL_POSITION, HORIZONTAL)):
                with self.subTest(handle_angle=angle, orientation=quat):
                    env, observer = physical_fixture(handle_angle=angle)
                    set_free(env, 'R11', position, quat)
                    result = held_samples(observer)
                    evidence = result['terminal_evidence']['R09-03']
                    self.assertTrue(result['terminal'], evidence)
                    self.assertTrue(evidence['location_ok'], evidence)
                    self.assertTrue(evidence['destination_support'], evidence)
                    self.assertTrue(evidence['released'], evidence)
                    self.assertTrue(evidence['open_basket_protrusion_allowed'])
                    self.assertEqual(evidence['placement_z_basis'], 'object_bottom_at_basket_floor')
                    self.assertAlmostEqual(evidence['object_bottom_z_m'], .7589)
                    self.assertAlmostEqual(evidence['basket_floor_z_m'], .759)
                    if angle and quat == UPRIGHT:
                        self.assertGreater(evidence['object_bounds'][1][2],
                                           evidence['target_region'][1][2]
                                           + observer.thresholds['placement_z_tol_m'])

    def test_folding_handle_during_deposit_does_not_reset_hold(self):
        env, observer = physical_fixture(handle_angle=0.)
        set_free(env, 'R11', UPRIGHT_POSITION)
        first = held_samples(observer, .55)
        self.assertFalse(first['terminal'])
        hinge = env.model.joint('R13_folding_handle_joint').id
        env.data.qpos[env.model.jnt_qposadr[hinge]] = np.pi/2
        mujoco.mj_forward(env.model, env.data)
        for tick in range(12, 26):
            result = sample(observer, tick*.05)
        evidence = result['terminal_evidence']['R09-03']
        self.assertTrue(result['terminal'], evidence)
        self.assertLess(evidence['target_region'][1][2],
                        first['terminal_evidence']['R09-03']['target_region'][1][2])

    def test_outside_wrong_basket_airborne_floor_rim_held_and_motion_rejected(self):
        cases = {
            'outside': (2.7, 2., .8689),
            'wrong_basket': (3., 2., .8689),
            'airborne': (2., 2., 1.3),
            'floor': (2., 2., .1099),
            'rim': (2.18, 2., 1.0099),
            'held': UPRIGHT_POSITION,
            'moving': UPRIGHT_POSITION,
            'spinning': UPRIGHT_POSITION,
        }
        for name, position in cases.items():
            with self.subTest(case=name):
                env, observer = physical_fixture()
                set_free(env, 'R11', position)
                if name == 'held':
                    hand = env.model.body('g1_right_hand_palm_link').id
                    env.model.body_pos[hand] = [2., 1.9301, .8689]
                if name in ('moving', 'spinning'):
                    joint = env.model.joint('R11_free').id
                    dof = env.model.jnt_dofadr[joint]
                    env.data.qvel[dof + (3 if name == 'spinning' else 0)] = .5
                mujoco.mj_forward(env.model, env.data)
                result = held_samples(observer)
                evidence = result['terminal_evidence']['R09-03']
                self.assertFalse(result['terminal'], evidence)
                if name in ('outside', 'wrong_basket', 'floor', 'rim'):
                    self.assertFalse(evidence['location_ok'], evidence)
                if name in ('outside', 'wrong_basket', 'floor', 'airborne'):
                    self.assertFalse(evidence['destination_support'], evidence)
                if name == 'held':
                    self.assertTrue(evidence['destination_support'], evidence)
                    self.assertFalse(evidence['released'], evidence)
                if name in ('moving', 'spinning'):
                    self.assertTrue(evidence['location_ok'], evidence)
                    self.assertTrue(evidence['released'], evidence)
                    key = 'relative_speed_mps' if name == 'moving' else 'relative_angular_speed_rps'
                    self.assertGreater(evidence[key], .25, evidence)

    def test_stable_deposit_requires_full_one_second(self):
        env, observer = physical_fixture()
        self.assertEqual(observer.thresholds['hold_s'], 1.)
        set_free(env, 'R11', UPRIGHT_POSITION)
        result = held_samples(observer, 1.)
        evidence = result['terminal_evidence']['R09-03']
        self.assertTrue(evidence['location_ok'], evidence)
        self.assertTrue(evidence['destination_support'], evidence)
        self.assertTrue(evidence['released'], evidence)
        self.assertFalse(result['terminal'], evidence)
        self.assertTrue(sample(observer, 1.10)['terminal'])

    def test_other_container_tasks_keep_upper_height_limit(self):
        env, observer = physical_fixture('R01')
        set_free(env, 'R11', UPRIGHT_POSITION)
        result = held_samples(observer)
        evidence = result['terminal_evidence']['R01-03']
        self.assertFalse(result['terminal'], evidence)
        self.assertFalse(evidence['location_ok'], evidence)
        self.assertTrue(evidence['destination_support'], evidence)
        self.assertNotIn('open_basket_protrusion_allowed', evidence)


if __name__ == '__main__':
    unittest.main(verbosity=2)
