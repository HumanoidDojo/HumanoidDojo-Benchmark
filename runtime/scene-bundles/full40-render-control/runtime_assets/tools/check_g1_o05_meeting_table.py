"""O05 meeting-table scoring, fixed initial basket pose and friction checks.

Controlled MuJoCo poses verify predicates and freezing, not robot task success.
"""
from pathlib import Path
import json
import sys
import unittest

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, '/home/wbc/projects/humanoidbench')
from check_g1_scoring_observer import toy, sample, set_free, fingerprint
from check_g1_o04_terminal_freeze import scoring_fixture
from g1_scoring_observer import SceneScoringObserver
from g1_humanoidbench_teleop import hold_completed_scene
from g1_sonic_demo import SceneReset


XML = '''<mujoco><worldbody><geom type="plane" size="4 4 .1"/>
 <body name="table" pos="2 2 0">
  <geom name="tabletop" type="box" pos="0 0 .735" size=".57 .4 .015"/>
  <geom name="lower_crossbar" type="box" pos="0 0 .03" size=".5 .05 .01"/>
 </body>
 <body name="cabinet" pos="2 3.7 0">
  <geom name="shelf" type="box" pos="0 0 .65" size=".57 .25 .01"/>
  <geom name="roof" type="box" pos="0 0 1.22" size=".57 .25 .01"/>
 </body>
 <body name="source" pos="2 3 .65"><geom type="box" size=".6 .3 .01"/></body>
 <body name="basket" pos="2 3 .7749"><freejoint/><geom type="box" size=".22 .16 .115" mass=".32"/></body>
 <body name="g1_pelvis" pos="3.5 3.5 .8"/>
 <body name="g1_left_hand_palm_link" pos="1.761 3 .7749"><geom type="box" size=".02 .06 .02"/></body>
 <body name="g1_right_hand_palm_link" pos="2.239 3 .7749"><geom type="box" size=".02 .06 .02"/></body>
 </worldbody></mujoco>'''


def fixture(*, authored=True):
    goals = {'placement': {'table': {
        'local_min': [-.57, -.4, .75], 'local_max': [.57, .4, 1.35],
        'support_geom': 'tabletop'}}} if authored else {}
    env = toy(XML, 'O05', ['basket', 'table'], goals=goals)
    env.scene = 'office'
    return env


def hands(env, center=None):
    for side, dx in [('left', -.239), ('right', .239)]:
        p = np.asarray(center) + [dx, 0, 0] if center is not None else [3.5, 3.5, 1]
        env.model.body_pos[env.model.body('g1_' + side + '_hand_palm_link').id] = p
    mujoco.mj_forward(env.model, env.data)


class O05MeetingTableTests(unittest.TestCase):
    def test_bimanual_transport_deposit_finishes_and_freezes(self):
        env = fixture()
        with scoring_fixture(env) as runtime:
            runtime.start()
            def tick(at):
                env.data.time = float(at)
                runtime.capture_step()
                runtime.tick(force=True)
            set_free(env, 'basket', (2, 3, 1.04))
            hands(env, (2, 3, 1.04))
            for at in np.arange(.05, .31, .05):
                tick(at)
            self.assertTrue(runtime.snapshot()['phases'][0]['complete'])
            set_free(env, 'basket', (2, 2, 1.04))
            hands(env, (2, 2, 1.04))
            for at in np.arange(.35, .66, .05):
                tick(at)
            self.assertTrue(runtime.snapshot()['phases'][1]['complete'])
            set_free(env, 'basket', (2, 2, .8649))
            hands(env)
            tick(.70)
            self.assertFalse(runtime.finished, 'A brief deposit must not freeze')
            for at in np.arange(.75, 1.96, .05):
                tick(at)
                if runtime.finished:
                    break
            result = runtime.snapshot()
            self.assertTrue(runtime.finished, result)
            self.assertTrue(result['terminal'])
            self.assertTrue(all(p['complete'] for p in result['phases']))
            self.assertEqual(result['finish_reason'], 'completed')
            stored = json.loads((runtime.quality_folder/'result.json').read_text())['outcome']
            for key in ('task_name', 'terminal_rule', 'failure_rule', 'scoring_condition_version',
                        'task_object_bindings', 'official_score', 'terminal'):
                self.assertEqual(stored[key], result[key], key)
            self.assertNotIn('收纳柜', stored['task_name'])
            self.assertTrue(all('收纳柜' not in p['completion_rule'] for p in stored['phases']))
            from g1_scoring_panel import _Store
            store = _Store(runtime.output_dir)
            store.publish(result)
            panel = store.episode(runtime.episode_id)['snapshot']
            self.assertEqual(panel['phases'], result['phases'])
            self.assertEqual(panel['terminal_rule'], stored['terminal_rule'])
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

    def test_old_cabinet_floor_airborne_held_and_moving_rejected(self):
        cases = [('old_cabinet_shelf', (2, 3.7, .7749)),
                 ('cabinet_roof', (2, 3.7, 1.3449)),
                 ('lower_layer', (2, 2, .1549)),
                 ('front_floor', (2, 1, .1149)),
                 ('source', (2, 3, .7749)),
                 ('airborne', (2, 2, 1.04)),
                 ('outside', (2.9, 2, .8649)),
                 ('held', (2, 2, .8649)),
                 ('moving', (2, 2, .8649))]
        for label, position in cases:
            with self.subTest(label=label):
                env = fixture()
                observer = SceneScoringObserver(env).start()
                set_free(env, 'basket', position)
                hands(env, position if label == 'held' else None)
                if label == 'moving':
                    env.data.qvel[0] = .2
                    mujoco.mj_forward(env.model, env.data)
                for tick in range(26):
                    result = sample(observer, tick*.05)
                self.assertFalse(result['terminal'], result['terminal_evidence'])

    def test_missing_authored_tabletop_cannot_fall_back_to_heuristic(self):
        env = fixture(authored=False)
        observer = SceneScoringObserver(env).start()
        set_free(env, 'basket', (2, 2, .8649))
        hands(env)
        for tick in range(26):
            result = sample(observer, tick*.05)
        self.assertFalse(result['terminal'])
        self.assertIn('destination_tabletop', observer.unavailable)

    def test_transport_requires_both_hands(self):
        env = fixture()
        observer = SceneScoringObserver(env).start()
        set_free(env, 'basket', (2, 3, 1.04))
        hands(env, (2, 3, 1.04))
        for at in np.arange(.05, .31, .05):
            result = sample(observer, float(at))
        self.assertTrue(result['phases']['O05-01']['complete'])
        set_free(env, 'basket', (2, 2, 1.04))
        hands(env, (2, 2, 1.04))
        env.model.body_pos[env.model.body('g1_left_hand_palm_link').id] = [3.5, 3.5, 1]
        mujoco.mj_forward(env.model, env.data)
        for at in np.arange(.35, .76, .05):
            result = sample(observer, float(at))
        self.assertFalse(result['phases']['O05-02']['complete'])
        hands(env, (2, 2, 1.04))
        for at in np.arange(.80, 1.16, .05):
            result = sample(observer, float(at))
        self.assertTrue(result['phases']['O05-02']['complete'])

    def test_actual_meeting_table_accepts_basket_and_rejects_old_destinations(self):
        from humanoidbench.env import SceneEnv
        from g1_humanoidbench_tasks import configure
        from humanoidbench.execution.plans import program
        with SceneEnv('office', robot=False, task='O05') as env:
            configure(env)
            self.assertEqual(env.task['scoring_condition_version'], 'o05-three-chair-meeting-table-20261114-partial-overhang')
            self.assertEqual(env.task['objects'], ['O08', 'O17__meeting_table'])
            self.assertIn('三把绿色椅子', env.task['instruction'])
            plan = program('office', 'O05')
            self.assertTrue(all(s['mode'] == 'surface' and s['destination'] == 'O17__meeting_table'
                                for s in plan['steps'] if s['kind'] in ('place', 'cargo')))
            initial = fingerprint(env)
            observer = SceneScoringObserver(env).start()
            self.assertEqual(initial, fingerprint(env))
            set_free(env, 'O08', (5.8499999, 1.45, .73999657))
            for tick in range(26):
                result = sample(observer, tick*.05)
            ev = result['terminal_evidence']['O05-03']
            self.assertTrue(result['terminal'], ev)
            self.assertTrue(ev['destination_support'])
            self.assertTrue(ev['released'])
            np.testing.assert_allclose(ev['target_region'],
                [[5.14499988, 1.04499999, .74000002],
                 [6.55499992, 1.85500001, 1.34000002]], atol=1e-7)
            self.assertEqual(result['metrics']['target_region_provenance']['O17__meeting_table']['support_geom'], 'office_c268')
            for i, (label, position) in enumerate([
                    ('old_cabinet_shelf', (3.08, 5.708, .65999657)),
                    ('cabinet_roof', (3.08, 5.708, 1.22999657)),
                    ('other_desk', (4.45, 4.8, .74999657)),
                    ('above_table_airborne', (5.8499999, 1.45, .95))]):
                with self.subTest(label=label):
                    set_free(env, 'O08', position)
                    result = sample(observer, 1.35 + i*.10)
                    self.assertFalse(result['terminal'])
                    self.assertFalse(result['terminal_evidence']['O05-03']['location_ok'])

    def test_fixed_basket_pose_and_friction_across_64_random_resets(self):
        from humanoidbench.env import SceneEnv
        from g1_humanoidbench_tasks import configure
        from g1_humanoidbench_bridge import SonicAdapter
        from g1_humanoidbench_camera_mounts import attach_camera_mounts
        from g1_spatial_randomization import SpatialRandomizer
        from humanoidbench.execution.geometry import Geometry
        with SceneEnv('office', robot=True, task='O05') as env:
            configure(env)
            self.assertEqual(env.task['local_override_status']['status'], 'applied')
            attach_camera_mounts(env)
            adapter = SonicAdapter(env, Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl'))
            adapter.initialize()
            basket = env.model.body('O08').id
            original = env.data.xquat[basket].copy()
            original_position = env.data.xpos[basket].copy()
            self.assertEqual(env.model.jnt_type[env.model.body_jntadr[basket]],
                             mujoco.mjtJoint.mjJNT_FREE)
            geoms = Geometry(env).ids('O08')
            self.assertEqual(len(geoms), 11)
            np.testing.assert_allclose(env.model.geom_friction[geoms],
                np.tile([8.0, .12, .016], (len(geoms), 1)), atol=1e-12)
            self.assertTrue(np.all(env.model.geom_priority[geoms] >= 2))
            contacts = [c for c in env.data.contact if c.geom1 in geoms or c.geom2 in geoms]
            self.assertTrue(contacts, 'Expected genuine basket/source support contacts')
            for contact in contacts:
                np.testing.assert_allclose(contact.friction, [8.0, 8.0, .12, .016, .016], atol=1e-12)
            from g1_motion_quality_observer import MotionQualityObserver
            scoring = SceneScoringObserver(env).start()
            quality = MotionQualityObserver(env, scoring).start(epoch='controlled-regression')
            from g1_task_scoring import SOURCE_RUBRIC_SHA256
            self.assertEqual(quality.config['rubric_sha256'], SOURCE_RUBRIC_SHA256)
            self.assertEqual(quality.rules[1]['hand'], 'both')
            self.assertEqual(quality.rules[1]['destination'], 'O17__meeting_table')
            self.assertEqual(quality.rules[1]['mode'], 'surface')
            self.assertEqual(quality.bindings[1]['rule']['mode'], 'surface')
            self.assertEqual(quality.bindings[1]['hand_requirement'], 'both')
            self.assertIn('会议桌', quality.bindings[1]['phase_name'])
            self.assertEqual(set(quality.initial_state['goals']), {'O17__meeting_table'})
            randomizer = SpatialRandomizer(env, seed=20261113)
            for _ in range(64):
                manifest = randomizer.reset(adapter=adapter)
                self.assertEqual(manifest['status'], 'accepted')
                self.assertEqual(manifest['group_deltas'][0]['dx_m'], 0)
                self.assertEqual(manifest['group_deltas'][0]['dy_m'], 0)
                self.assertEqual(manifest['group_deltas'][0]['yaw_rad'], 0)
                np.testing.assert_allclose(env.data.xquat[basket], original, atol=1e-12)
                np.testing.assert_allclose(env.data.xpos[basket], original_position, atol=1e-12)
                np.testing.assert_allclose(env.model.geom_friction[geoms],
                    np.tile([8.0, .12, .016], (len(geoms), 1)), atol=1e-12)

    def test_score_uses_new_target_and_exact_stage_budgets(self):
        from g1_task_scoring import TaskScorer
        scorer = TaskScorer('O05')
        self.assertEqual(scorer.task['objects'], ['O08', 'O17__meeting_table'])
        self.assertIn('会议桌', scorer.task['terminal'])
        self.assertAlmostEqual(sum(p['max'] for p in scorer.task['phases']), 100.)
        np.testing.assert_allclose([p['max'] for p in scorer.task['phases']],
                                   [200/7, 200/7, 300/7])
        scorer.start(0.)
        scorer.update(dict(sim_time=1., terminal=True, constraints_ok=True,
            phases={p['id']: {'complete': True, 'evidence': {'fixture': True}}
                    for p in scorer.task['phases']}))
        for phase in scorer.task['phases']:
            scorer.set_quality(phase['id'], F=80., B=90., reviewer='controlled arithmetic fixture')
        result = scorer.finish('completed')
        self.assertEqual(result['status'], 'success')
        self.assertAlmostEqual(result['official_score'], 86.)
        self.assertEqual(result['task_object_bindings'], ['O08', 'O17__meeting_table'])
        self.assertIn('超时', result['failure_rule'])
        self.assertTrue(all('收纳柜' not in p['completion_rule'] for p in result['phases']))

    def test_incomplete_goal_and_fall_are_failure_zero_not_success(self):
        from g1_task_scoring import TaskScorer
        for label in ('wrong_destination', 'timeout', 'fall'):
            with self.subTest(label=label):
                scorer = TaskScorer('O05')
                scorer.start(0.)
                observation = dict(sim_time=1., terminal=label == 'fall', constraints_ok=True,
                    phases={p['id']: {'complete': True} for p in scorer.task['phases']})
                if label == 'fall':
                    observation['fatal_events'] = [{'code': 'fall', 'message': 'controlled fixture'}]
                scorer.update(observation)
                for phase in scorer.task['phases']:
                    scorer.set_quality(phase['id'], F=100., B=100., reviewer='controlled arithmetic fixture')
                result = scorer.finish('timeout' if label == 'timeout' else 'user_stop')
                self.assertFalse(result['success'])
                self.assertEqual(result['status'], 'failed')
                self.assertEqual(result['official_score'], 0.)
                self.assertEqual(result['process_score'], 100.)


if __name__ == '__main__':
    unittest.main()
