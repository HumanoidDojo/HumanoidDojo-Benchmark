"""R07 native checkout contacts and task configuration; no controller/UI runs.

The production SceneEnv and configure() provide the actual retail collision
geometry, G1 hands and task regions. Set controlled poses/velocities, solve
contacts with mj_forward, and sample the production observer. Contact forces,
support identities, release and stability predicates are never mocked.
"""
import argparse
import copy
import io
import json
from pathlib import Path
import unittest

import mujoco
import numpy as np

from humanoidbench.env import SceneEnv
from humanoidbench.tasks import catalog, spec as source_spec
from humanoidbench.execution.geometry import Geometry

from g1_humanoidbench_tasks import configure, spec
from g1_humanoidbench_r07_checkout import CONDITION_VERSION, configure_task
from g1_scoring_observer import SceneScoringObserver


EVIDENCE = {}


def set_free(env, name, position, quaternion=(1., 0., 0., 0.)):
    joint = env.model.body_jntadr[env.model.body(name).id]
    if env.model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError(f'Native fixture requires a free body: {name}')
    address = env.model.jnt_qposadr[joint]
    env.data.qpos[address:address+7] = [*position, *quaternion]
    dof = env.model.jnt_dofadr[joint]
    env.data.qvel[dof:dof+6] = 0.
    mujoco.mj_forward(env.model, env.data)


def samples(observer, first=1, last=27):
    result = None
    for tick in range(first, last+1):
        observer.d.time = tick*.05
        observer.capture_step()
        result = observer.observe()
    return result


class R07CheckoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = SceneEnv('retail', robot=True, task='R07')
        configure(cls.env)

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def setUp(self):
        self.env.reset()
        self.observer = SceneScoringObserver(self.env).start()

    def evidence(self, name, result):
        ev = result['terminal_evidence']['R07-04']
        EVIDENCE[name] = copy.deepcopy(ev)
        return ev

    def test_configuration_binds_exact_panel_before_region_selection(self):
        task = self.env.task
        self.assertEqual(task['objects'], ['R06_hinge', 'R12', 'R01'])
        self.assertEqual(task['scoring_condition_version'], CONDITION_VERSION)
        self.assertNotIn('R02', task['goals']['placement'])
        anchors = {r['anchor'] for r in task['physics_profile']['operation_regions']}
        self.assertIn('R01', anchors)
        self.assertNotIn('R02', anchors)
        region = Geometry(self.env).region('R01')
        panel = self.env.model.geom(task['checkout_placement']['support_geom']).id
        panel_lo, panel_hi = Geometry(self.env).geom_bounds(panel)
        np.testing.assert_allclose(region[0][:2], panel_lo[:2]+.02, atol=1e-8)
        np.testing.assert_allclose(region[1][:2], panel_hi[:2]-.02, atol=1e-8)
        self.assertAlmostEqual(region[0][2], panel_hi[2])
        self.assertLess(region[0][2], Geometry(self.env).bounds('R01')[1][2]-.2)
        self.assertEqual(task['checkout_placement']['source_sha256'], task['source_sha256'])
        EVIDENCE['configured_task'] = copy.deepcopy(task)

    def test_spec_and_hook_are_idempotent_and_do_not_mutate_other_tasks(self):
        first, second = spec('retail', 'R07'), spec('retail', 'R07')
        self.assertEqual(first, second)
        configure_task('retail', second)
        self.assertEqual(first, second)
        self.assertEqual(source_spec('retail', 'R07')['objects'], ['R06_hinge', 'R12', 'R02'])
        # Every non-R07 task is an explicit no-op for this hook, independently
        # of the ordinary configuration those tasks receive elsewhere.
        count = 0
        for task in catalog():
            if task['id'] == 'R07':
                continue
            for scene in task['scenes']:
                row = source_spec(scene, task['id'])
                original = copy.deepcopy(row)
                configure_task(scene, row)
                self.assertEqual(row, original)
                count += 1
        before = spec('retail', 'R02')
        spec('retail', 'R07')
        self.assertEqual(before, spec('retail', 'R02'))
        EVIDENCE['configuration_isolation'] = {'other_scene_tasks_checked': count,
                                              'upstream_R07_destination_unchanged': 'R02'}

    def test_upright_bottle_on_r01_actual_tabletop_passes(self):
        set_free(self.env, 'R12', (1.54, 1.65, .9099))
        result = samples(self.observer)
        ev = self.evidence('r01_upright', result)
        self.assertTrue(result['terminal'], ev)
        self.assertTrue(ev['location_ok'])
        self.assertTrue(ev['destination_support'])
        self.assertTrue(ev['released'])
        self.assertEqual(ev['checkout_region_source_geom'], self.env.task['checkout_placement']['support_geom'])

    def test_horizontal_bottle_on_clear_table_and_near_user_bounds_passes(self):
        q = 2**-.5
        for name, position in [('clear_tabletop', (1.50, 1.80, .9519)),
                               ('near_user_bounds', (1.4205, 1.6577, .9519))]:
            with self.subTest(name=name):
                self.env.reset()
                observer = SceneScoringObserver(self.env).start()
                set_free(self.env, 'R12', position, (q, 0., q, 0.))
                result = samples(observer)
                ev = self.evidence('r01_horizontal_'+name, result)
                self.assertTrue(result['terminal'], ev)
                self.assertTrue(ev['destination_support'])
                self.assertTrue(ev['released'])

    def test_old_r02_destination_is_rejected(self):
        set_free(self.env, 'R12', (9.5, 2.2, .8899))
        result = samples(self.observer)
        ev = self.evidence('old_r02_rejected', result)
        self.assertFalse(result['terminal'], ev)
        self.assertFalse(ev['location_ok'])
        self.assertFalse(ev['destination_support'])

    def test_normal_height_tolerance_accepts_low_base_and_rejects_high_accessory(self):
        # POS base retail_c258 is 3 cm above the tabletop, inside the ordinary
        # 4 cm placement tolerance. Keep the existing R01 body-support rule.
        set_free(self.env, 'R12', (1.34, 1.60, .9399))
        result = samples(self.observer)
        ev = self.evidence('low_pos_base_within_height_tolerance', result)
        self.assertTrue(ev['location_ok'], ev)
        self.assertTrue(ev['destination_support'], ev)
        self.assertTrue(result['terminal'], ev)
        # The retained printer is also owned by R01, but its top is
        # 11 cm above the table. The old fixed scanner was replaced by the
        # independent graspable R11 scanner; do not rely on its removed proxy.
        # Body ownership must not bypass normal placement-height limits.
        self.env.reset()
        observer = SceneScoringObserver(self.env).start()
        set_free(self.env, 'R12', (1.06, 1.58, 1.0199))
        result = samples(observer)
        ev = self.evidence('high_checkout_accessory_rejected', result)
        self.assertTrue(ev['destination_support'], ev)
        self.assertFalse(ev['location_ok'], ev)
        self.assertFalse(result['terminal'], ev)

    def test_airborne_near_surface_is_rejected(self):
        set_free(self.env, 'R12', (1.54, 1.65, .9299))
        result = samples(self.observer)
        ev = self.evidence('airborne_rejected', result)
        self.assertTrue(ev['location_ok'], ev)
        self.assertFalse(ev['destination_support'], ev)
        self.assertFalse(result['terminal'], ev)

    def test_real_g1_hand_contact_prevents_release(self):
        set_free(self.env, 'R12', (1.54, 1.65, .9099))
        hand_geom = Geometry(self.env).ids('g1_right_wrist_yaw_link')[0]
        offset = np.array([1.54-.07, 1.65, 1.0299])-self.env.data.geom_xpos[hand_geom]
        root_joint = self.env.model.body_jntadr[self.env.model.body('g1_pelvis').id]
        address = self.env.model.jnt_qposadr[root_joint]
        self.env.data.qpos[address:address+3] += offset
        mujoco.mj_forward(self.env.model, self.env.data)
        result = samples(self.observer)
        ev = self.evidence('real_g1_contact_rejected', result)
        self.assertIn('right', ev['hand_sides'], ev)
        self.assertFalse(ev['released'], ev)
        self.assertFalse(result['terminal'], ev)

    def test_motion_and_full_one_second_hold_remain_required(self):
        for axis, name in ((0, 'translating'), (3, 'spinning')):
            with self.subTest(name=name):
                self.env.reset()
                observer = SceneScoringObserver(self.env).start()
                set_free(self.env, 'R12', (1.54, 1.65, .9099))
                dof = self.env.model.jnt_dofadr[self.env.model.joint('R12_free').id]
                self.env.data.qvel[dof+axis] = .5
                mujoco.mj_forward(self.env.model, self.env.data)
                result = samples(observer)
                ev = self.evidence(name+'_rejected', result)
                self.assertTrue(ev['destination_support'], ev)
                self.assertFalse(result['terminal'], ev)
        self.env.reset()
        observer = SceneScoringObserver(self.env).start()
        set_free(self.env, 'R12', (1.54, 1.65, .9099))
        early = samples(observer, 1, 20)
        ev = self.evidence('short_hold_rejected', early)
        self.assertTrue(ev['destination_support'], ev)
        self.assertLess(ev['hold_seconds'], 1.)
        self.assertFalse(early['terminal'], ev)
        late = samples(observer, 21, 24)
        self.assertTrue(late['terminal'], self.evidence('full_hold_passed', late))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path,
                        default=Path(__file__).parent/'r07-checkout-freeze-validation-20261119')
    args = parser.parse_args()
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(R07CheckoutTests)
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/'native_checkout_tests.log').write_text(stream.getvalue())
    report = {'success': result.wasSuccessful(), 'tests_run': result.testsRun,
              'failures': len(result.failures), 'errors': len(result.errors),
              'method': 'native SceneEnv(robot=True) + production configure and observer; solved MuJoCo contacts',
              'scope': 'placement/configuration regression; controlled poses are not a policy rollout',
              'condition_version': CONDITION_VERSION, 'evidence': EVIDENCE}
    (args.output_dir/'native_checkout.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print(stream.getvalue(), end='')
    print('Evidence:', args.output_dir/'native_checkout.json')
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
