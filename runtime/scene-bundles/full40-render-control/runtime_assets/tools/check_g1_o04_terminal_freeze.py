"""O04 tabletop and finish regressions with genuine MuJoCo contact fixtures.

Controlled poses establish scoring behavior, not robot benchmark success.
"""
from pathlib import Path
from contextlib import contextmanager
import sys
import tempfile
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, '/home/wbc/projects/humanoidbench')
from check_g1_scoring_observer import toy, sample, set_free, fingerprint
from check_g1_scoring_runtime import FixtureQualityObserver
from g1_scoring_observer import SceneScoringObserver
from g1_scoring_runtime import ScoringRuntime
from g1_humanoidbench_teleop import hold_completed_scene
from g1_sonic_demo import SceneReset


XML = '''<mujoco><worldbody><geom type="plane" size="4 4 .1"/>
 <body name="desk" pos="2 2 0">
  <geom name="tabletop" type="box" pos="0 0 .735" size=".8 .4 .015"/>
  <geom name="monitor_base" type="box" pos=".12 .15 .76" size=".12 .09 .0075"/>
 </body>
 <body name="other_desk" pos="2 .5 0"><geom type="box" pos="0 0 .735" size=".8 .4 .015"/></body>
 <body name="source" pos="2 3 .655"><geom type="box" size=".8 .3 .025"/></body>
 <body name="box" pos="2 3 .72"><freejoint/><geom type="box" size=".15 .10 .04" mass=".4"/></body>
 <body name="neighbor" pos="2.4 3 .72"><freejoint/><geom type="box" size=".05 .08 .04" mass=".2"/></body>
 <body name="g1_pelvis" pos="3.5 3.5 .8"/>
 <body name="g1_right_hand_palm_link" pos="2 2.881 .72"><geom type="box" size=".06 .02 .02"/></body>
 </worldbody></mujoco>'''


def fixture(*, goals=None):
    env = toy(XML, 'O04', ['box', 'desk'], goals=goals,
              catalog={'movable': [dict(id='neighbor', body='neighbor', asset='file_box')]})
    env.scene = 'office'
    return env


def hand(env, position):
    env.model.body_pos[env.model.body('g1_right_hand_palm_link').id] = position
    mujoco.mj_forward(env.model, env.data)


@contextmanager
def scoring_fixture(env):
    with tempfile.TemporaryDirectory() as out, patch(
            'g1_motion_quality_observer.MotionQualityObserver', FixtureQualityObserver):
        runtime = ScoringRuntime(env, out)
        try:
            yield runtime
        finally:
            runtime.finish('fixture_cleanup')


class O04FreezeTests(unittest.TestCase):
    def test_complete_grasp_transport_deposit_ends_and_freezes(self):
        env = fixture()
        with scoring_fixture(env) as runtime:
            runtime.start()
            def tick(at):
                env.data.time = at
                runtime.capture_step()
                runtime.tick(force=True)
            for at in (.05, .10, .15, .20):
                tick(at)
            self.assertTrue(runtime.snapshot()['phases'][0]['complete'])
            set_free(env, 'box', (2, 1.8, 1.04))
            hand(env, (2, 1.681, 1.04))
            for at in (.25, .30, .35, .40, .45):
                tick(at)
            self.assertTrue(runtime.snapshot()['phases'][1]['complete'])
            set_free(env, 'box', (2, 1.8, .7899))
            hand(env, (3.5, 3.5, 1))
            tick(.50)
            self.assertFalse(runtime.finished, 'Brief deposit incorrectly ends task')
            for at in np.arange(.55, 1.70, .05):
                tick(float(at))
                if runtime.finished:
                    break
            result = runtime.snapshot()
            self.assertTrue(runtime.finished)
            self.assertEqual(result['finish_reason'], 'completed')
            self.assertTrue(result['terminal'])
            self.assertTrue(all(p['complete'] for p in result['phases']))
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

    def test_other_desk_airborne_held_and_moving_are_rejected(self):
        for label, position in [('other_desk', (2, .5, .7899)),
                                ('airborne', (2, 1.8, 1.04)),
                                ('held', (2, 1.8, .7899)),
                                ('moving', (2, 1.8, .7899))]:
            with self.subTest(label=label):
                env = fixture()
                observer = SceneScoringObserver(env).start()
                set_free(env, 'box', position)
                hand(env, (2, 1.681, .7899) if label == 'held' else (3.5, 3.5, 1))
                if label == 'moving':
                    env.data.qvel[0] = .2
                    mujoco.mj_forward(env.model, env.data)
                for tick in range(26):
                    result = sample(observer, tick*.05)
                self.assertFalse(result['terminal'])

    def test_explicit_authored_region_has_priority(self):
        env = fixture(goals={'placement': {'desk': {
            'local_min': [-.2, -.38, .75], 'local_max': [.2, -.02, 1.35]}}})
        observer = SceneScoringObserver(env).start()
        set_free(env, 'box', (2.5, 1.8, .7899))
        hand(env, (3.5, 3.5, 1))
        for tick in range(26):
            result = sample(observer, tick*.05)
        self.assertFalse(result['terminal'], 'Authored placement region was widened')
        np.testing.assert_allclose(result['terminal_evidence']['O04-03']['target_region'],
                                   [[1.8, 1.62, .75], [2.2, 1.98, 1.35]])

    def test_actual_office_tabletop_accepts_supported_file_box(self):
        from humanoidbench.env import SceneEnv
        from g1_humanoidbench_tasks import configure
        with SceneEnv('office', robot=False, task='O04') as env:
            configure(env)
            self.assertEqual(env.task['objects'], ['O16', 'S01'])
            self.assertIn('S01', env.task['instruction'])
            self.assertEqual(env.task['scoring_condition_version'], 'o04-s01-desk-20261113')
            initial = fingerprint(env)
            observer = SceneScoringObserver(env).start()
            self.assertEqual(fingerprint(env), initial)
            # A real free-joint file box, flat on the clear part of S01.
            set_free(env, 'O16', (3.89, 4.55, .77465), (2**-.5, 0, 2**-.5, 0))
            for tick in range(26):
                result = sample(observer, tick*.05)
            evidence = result['terminal_evidence']['O04-03']
            self.assertTrue(result['terminal'], evidence)
            self.assertTrue(evidence['destination_support'])
            self.assertTrue(evidence['released'])
            np.testing.assert_allclose(evidence['target_region'],
                [[3.66999979, 4.42000019, .75000001],
                 [5.22999981, 5.18000021, 1.35000001]], atol=1e-6)
            self.assertEqual(result['metrics']['target_region_provenance']['S01']['tabletop_geom'],
                             'office_c199')
            # The former O02 destination no longer satisfies the task.
            set_free(env, 'O16', (6.44, 3.33, .77465), (2**-.5, 0, 2**-.5, 0))
            result = sample(observer, 1.35)
            self.assertFalse(result['terminal'])
            self.assertFalse(result['terminal_evidence']['O04-03']['destination_support'])


if __name__ == '__main__':
    unittest.main()
