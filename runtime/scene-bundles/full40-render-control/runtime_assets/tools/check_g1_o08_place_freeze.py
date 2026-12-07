"""Genuine MuJoCo cushion/seat contacts and O09 terminal freeze regressions."""
import unittest
from pathlib import Path
import sys

import mujoco
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), '/home/wbc/projects/humanoidbench']
from check_g1_scoring_observer import toy, sample, set_free
from check_g1_o04_terminal_freeze import scoring_fixture
from g1_scoring_observer import SceneScoringObserver
from g1_humanoidbench_teleop import hold_completed_scene
from g1_sonic_demo import SceneReset


XML = '''<mujoco><worldbody><geom type="plane" size="4 4 .1"/>
 <body name="chair" pos="2 2 0">
  <geom name="seat" type="box" pos="0 0 .46" size=".23 .245 .0425"/>
  <geom name="back" type="box" pos="-.20 0 .69" size=".0375 .245 .20"/>
 </body>
 <body name="other_chair" pos="2 .8 0">
  <geom type="box" pos="0 0 .46" size=".23 .245 .0425"/>
 </body>
 <body name="cushion" pos="2 3 .2039"><freejoint name="cushion_free"/>
  <geom type="box" size=".17 .04 .204" mass=".11"/>
 </body>
 <body name="g1_pelvis" pos="3.5 3.5 .8"/>
 <body name="g1_right_hand_palm_link" pos="3.5 3.5 1">
  <geom type="box" size=".06 .02 .02"/>
 </body>
 </worldbody></mujoco>'''


def fixture(task='O09'):
    env = toy(XML, task, ['cushion', 'chair'])
    env.scene = 'office'
    return env


def hand(env, xyz):
    env.model.body_pos[env.model.body('g1_right_hand_palm_link').id] = xyz
    mujoco.mj_forward(env.model, env.data)


class O09PlacementTests(unittest.TestCase):
    def test_upright_and_flat_supported_overhang_are_valid(self):
        for pose, quat in [((2, 2.22, .7064), (1, 0, 0, 0)),
                           ((2, 2.12, .5424), (2**-.5, 2**-.5, 0, 0))]:
            with self.subTest(pose=pose):
                env = fixture()
                ob = SceneScoringObserver(env).start()
                set_free(env, 'cushion', pose, quat)
                result = sample(ob, .05)
                ev = result['phases']['O09-03']['evidence']
                self.assertTrue(ev['current'])
                self.assertTrue(ev['partial_overhang_allowed'])
                self.assertTrue(ev['cushion_com_in_seat'])
                self.assertEqual(ev['required_seat_geom'], 'seat')
                self.assertGreaterEqual(ev['destination_support_force_n'], ev['required_destination_support_force_n'])
                self.assertGreater(ev['object_bounds'][1][1], ev['target_region'][1][1]+ev['placement_xy_tolerance_m'])

    def test_wrong_chair_floor_airborne_hand_and_motion_are_rejected(self):
        cases = [('wrong_chair', (2, .8, .7064)), ('floor', (2, 2, .2039)),
                 ('airborne', (2, 2.22, 1.0)), ('held', (2, 2.22, .7064)),
                 ('moving', (2, 2.22, .7064)), ('spinning', (2, 2.22, .7064)),
                 ('com_outside_seat', (2.24, 2, .7064)),
                 ('back_only', (1.8, 2, 1.0939))]
        for label, pose in cases:
            with self.subTest(case=label):
                env = fixture()
                ob = SceneScoringObserver(env).start()
                set_free(env, 'cushion', pose)
                if label == 'held':
                    hand(env, (2, 2.161, .7064))
                if label in ('moving', 'spinning'):
                    j = env.model.joint('cushion_free').id
                    v = int(env.model.jnt_dofadr[j])
                    env.data.qvel[v+(3 if label == 'spinning' else 0)] = .5
                    mujoco.mj_forward(env.model, env.data)
                result = sample(ob, .05)
                ev = result['phases']['O09-03']['evidence']
                self.assertFalse(ev['current'], ev)
                if label == 'back_only':
                    self.assertFalse(ev['destination_support'])

    def test_other_surface_tasks_keep_full_bounds_policy(self):
        env = fixture('H06')
        ob = SceneScoringObserver(env).start()
        set_free(env, 'cushion', (2, 2.22, .7064))
        ev = sample(ob, .05)['phases']['H06-03']['evidence']
        self.assertFalse(ev['location_ok'])
        self.assertNotIn('partial_overhang_allowed', ev)

    def test_grasp_transport_overhang_release_finishes_after_one_second(self):
        env = fixture()
        with scoring_fixture(env) as runtime:
            runtime.start()
            def tick(at):
                env.data.time = float(at)
                runtime.capture_step()
                runtime.tick(force=True)
            set_free(env, 'cushion', (2, 3, .5))
            hand(env, (2, 2.941, .5))
            for at in (.05, .10, .15, .20):tick(at)
            self.assertTrue(runtime.snapshot()['phases'][0]['complete'])
            set_free(env, 'cushion', (2, 2.22, 1.04))
            hand(env, (2, 2.161, 1.04))
            for at in (.25, .30, .35, .40, .45):tick(at)
            self.assertTrue(runtime.snapshot()['phases'][1]['complete'])
            set_free(env, 'cushion', (2, 2.22, .7064))
            hand(env, (3.5, 3.5, 1))
            for at in np.arange(.50, 1.40, .05):tick(at)
            self.assertFalse(runtime.finished, 'Deposit shorter than 1 second froze')
            for at in np.arange(1.40, 1.75, .05):
                tick(at)
                if runtime.finished:break
            snap = runtime.snapshot()
            self.assertTrue(runtime.finished)
            self.assertEqual(snap['finish_reason'], 'completed')
            self.assertTrue(snap['terminal'])
            self.assertTrue(all(p['complete'] for p in snap['phases']))
            runtime.mark_execution_frozen()
            self.assertTrue(runtime.snapshot()['execution_frozen'])
            stopped_at = env.data.time
            count = []
            def pump(status):
                count.append(status)
                if len(count) == 3:raise SceneReset()
            with self.assertRaises(SceneReset):
                hold_completed_scene(pump, runtime, sleep=lambda _: None)
            self.assertEqual(env.data.time, stopped_at)

    def test_missing_transport_freezes_for_review_after_real_pickup(self):
        env = fixture()
        with scoring_fixture(env) as runtime:
            runtime.start()
            def tick(at):
                env.data.time = float(at)
                runtime.capture_step();runtime.tick(force=True)
            set_free(env, 'cushion', (2, 3, .5))
            hand(env, (2, 2.941, .5))
            for at in (.05, .10, .15, .20):tick(at)
            self.assertTrue(runtime.snapshot()['phases'][0]['complete'])
            set_free(env, 'cushion', (2, 2.22, .7064))
            hand(env, (3.5, 3.5, 1))
            for at in np.arange(.25, 1.55, .05):
                tick(at)
                if runtime.finished:break
            snap = runtime.snapshot()
            self.assertTrue(runtime.finished)
            self.assertEqual(snap['finish_reason'], 'terminal_pending_review')
            self.assertFalse(snap['phases'][1]['complete'])
            self.assertTrue(snap['phases'][2]['complete'])

    def test_initial_cushion_already_on_seat_does_not_invent_pickup(self):
        env = fixture()
        set_free(env, 'cushion', (2, 2.22, .7064))
        with scoring_fixture(env) as runtime:
            runtime.start()
            for at in np.arange(.05, 1.55, .05):
                env.data.time = float(at)
                runtime.capture_step();runtime.tick(force=True)
            self.assertTrue(runtime.snapshot()['terminal'])
            self.assertFalse(runtime.snapshot()['phases'][0]['complete'])
            self.assertFalse(runtime.finished)


if __name__ == '__main__':
    unittest.main(verbosity=2)
