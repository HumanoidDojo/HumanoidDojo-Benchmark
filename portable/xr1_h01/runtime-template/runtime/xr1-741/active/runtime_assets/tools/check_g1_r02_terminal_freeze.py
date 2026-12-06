"""R02 native basket contacts and runtime freeze regression; no policy runs."""
import unittest

import mujoco
import numpy as np

from check_g1_r01_terminal_freeze import fixture as runtime_fixture
from check_g1_scoring_observer import toy, set_free, sample
from g1_scoring_observer import SceneScoringObserver
from g1_humanoidbench_teleop import hold_completed_scene, hold_terminal_result
from g1_sonic_demo import SceneReset


XML = '''<mujoco><worldbody><geom type="plane" size="5 5 .1"/>
 <body name="basket" pos="2 2 .75">
  <geom name="bottom" type="box" size=".24 .16 .009"/>
  <geom type="box" pos=".231 0 .0795" size=".009 .16 .0705"/>
  <geom type="box" pos="-.231 0 .0795" size=".009 .16 .0705"/>
  <geom type="box" pos="0 .151 .0795" size=".24 .009 .0705"/>
  <geom type="box" pos="0 -.151 .0795" size=".24 .009 .0705"/>
 </body>
 <body name="other_basket" pos="3 2 .75"><geom type="box" size=".24 .16 .009"/></body>
 <body name="bottle" pos="2 3 1.0"><freejoint name="bottle_free"/>
  <geom type="cylinder" size=".042 .122" mass=".35"/>
 </body>
 <body name="g1_pelvis" pos="4 4 .8"/>
 <body name="g1_right_hand_palm_link" pos="4 4 1"><geom type="box" size=".03 .03 .03"/></body>
 </worldbody></mujoco>'''


def physical_fixture(task='R02'):
    env = toy(XML, task, ['bottle', 'basket'])
    env.scene = 'retail'
    return env, SceneScoringObserver(env).start()


class R02Tests(unittest.TestCase):
    def test_upright_protruding_and_horizontal_bottles_accepted(self):
        for position, quat in [((2, 2, .8809), (1, 0, 0, 0)),
                               ((2, 2, .8009), (2**-.5, 0, 2**-.5, 0))]:
            with self.subTest(position=position):
                env, observer = physical_fixture()
                set_free(env, 'bottle', position, quat)
                for t in np.arange(.05, 1.25, .05):
                    result = sample(observer, float(t))
                evidence = result['terminal_evidence']['R02-03']
                self.assertTrue(result['terminal'], evidence)
                self.assertTrue(evidence['destination_support'])
                self.assertTrue(evidence['released'])
                self.assertTrue(evidence['open_basket_protrusion_allowed'])

    def test_wrong_basket_airborne_floor_rim_held_and_motion_rejected(self):
        for name, pos in [('wrong_basket', (3, 2, .8809)), ('airborne', (2, 2, 1.3)),
                          ('floor', (2, 2, .122)), ('rim', (2.231, 2, 1.0219)),
                          ('held', (2, 2, .8809)), ('moving', (2, 2, .8809)),
                          ('spinning', (2, 2, .8809))]:
            with self.subTest(case=name):
                env, observer = physical_fixture()
                set_free(env, 'bottle', pos)
                if name == 'held':
                    env.model.body_pos[env.model.body('g1_right_hand_palm_link').id] = [2, 1.9281, .8809]
                if name in ('moving', 'spinning'):
                    joint = env.model.joint('bottle_free').id
                    env.data.qvel[env.model.jnt_dofadr[joint] + (3 if name == 'spinning' else 0)] = .5
                mujoco.mj_forward(env.model, env.data)
                for t in np.arange(.05, 1.25, .05):
                    result = sample(observer, float(t))
                self.assertFalse(result['terminal'], result['terminal_evidence'])

    def test_other_container_tasks_keep_height_limit(self):
        env, observer = physical_fixture('R01')
        set_free(env, 'bottle', (2, 2, .8809))
        result = sample(observer, .05)
        self.assertFalse(result['terminal_evidence']['R01-03']['location_ok'])

    def test_missing_transport_freezes_for_review_without_awarding_it(self):
        with runtime_fixture('R02') as (env, panel, runtime):
            runtime.start()
            env.template['phases']['R02-01']['complete'] = True
            env.data.time = .2
            runtime.tick(force=True)
            self.assertFalse(runtime.finished)
            env.template['phases']['R02-03']['complete'] = True
            env.template['terminal'] = True
            env.data.time = 1.5
            runtime.tick(force=True)
            self.assertTrue(runtime.finished)
            result = runtime.snapshot()
            self.assertEqual(result['finish_reason'], 'terminal_pending_review')
            self.assertEqual(result['status'], 'record_review')
            self.assertFalse(result['phases'][1]['complete'])
            self.assertIsNone(result['official_score'])
            self.assertTrue(hold_terminal_result(object(), False, runtime))
            runtime.mark_execution_frozen()
            frozen_at = env.data.time
            calls = []
            def pump(state):
                calls.append(state)
                if len(calls) == 3:
                    raise SceneReset()
            with self.assertRaises(SceneReset):
                hold_completed_scene(pump, runtime, sleep=lambda _: None)
            self.assertTrue(runtime.snapshot()['execution_frozen'])
            self.assertEqual(env.data.time, frozen_at)

    def test_no_pickup_no_goal_or_no_stable_deposit_does_not_freeze(self):
        for pickup, deposit, terminal in [(False, True, True), (True, False, False), (True, True, False)]:
            with self.subTest(pickup=pickup, deposit=deposit, terminal=terminal), runtime_fixture('R02') as (env, panel, runtime):
                runtime.start()
                env.template['phases']['R02-01']['complete'] = pickup
                env.template['phases']['R02-03']['complete'] = deposit
                env.template['terminal'] = terminal
                env.data.time = 1.5
                runtime.tick(force=True)
                self.assertFalse(runtime.finished)


if __name__ == '__main__':
    unittest.main(verbosity=2)
