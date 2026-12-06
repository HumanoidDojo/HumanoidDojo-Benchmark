"""Native R07 checkout edge regressions from recorded failed endpoints.

Restore the actual R12 COM, rotation and velocity from cases 17, 20 and 22 of
the 20261119_204114 run. Convert COM to the MuJoCo body origin using its native
inertial offset, solve contact forces in the real scene and sample the real
observer. These are controlled endpoint trials, not a replay/policy rollout;
no contacts, phase results or observer history are injected.
"""
import argparse
import copy
import io
import json
from pathlib import Path
import unittest

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from humanoidbench.env import SceneEnv
from humanoidbench.execution.geometry import Geometry
from g1_humanoidbench_tasks import configure
from g1_scoring_observer import SceneScoringObserver
from check_g1_r07_checkout import samples, set_free


SOURCE_RUN = 'retail_R07_20261119_204114_19d496'
CASES = {
    17: {
        'episode': '71531436fca2429fb3e228accf1b83d7',
        'com': [2.287308552999791, 1.8623183054244423, .9517998805281089],
        'rotation': [[-.5065708997056091, .7172734105725432, -.47843994195414286],
                     [-.27551865383731955, .39114513982352417, .8781201233203286],
                     [.8169916737391655, .5766492296691894, -.0005205408816288393]],
        'linear_velocity': [-.001097695655136935, .001967218374335656, .0013355476276838212],
        'angular_velocity': [-.04483284453795435, -.025046383909799352, .000007081172923415922],
    },
    20: {
        'episode': 'b779bdb7d74d456db7544475ffb093a6',
        'com': [2.013049277413404, 1.8677762383136447, .9518037609845884],
        'rotation': [[.07965728331764996, .6681783189087338, -.7397245780388465],
                     [.08725205395284946, .7345608047565764, .672909728861442],
                     [.9929963727504044, -.11814464971241323, .0002131874069864273]],
        'linear_velocity': [-.002386523670938338, .002173076391273346, .0006017933753007203],
        'angular_velocity': [-.05697914590568801, -.06258109474306763, .00000021763494447549816],
    },
    22: {
        'episode': 'da62edcb2c7f401f8fd2bb39f89d8f08',
        'com': [2.3085944678563237, 1.8369502042298695, .9518024231690321],
        'rotation': [[.3423922952013364, .6610015492553979, -.6677158587818062],
                     [.3075079861852298, .5926916698665192, .7444161624408364],
                     [.8878098640018963, -.46021031752102337, -.00033019408453413904]],
        'linear_velocity': [-.004736380650174118, .005026903265760403, -.002481779620721436],
        'angular_velocity': [-.12570534834931546, -.11820597471254739, -.000023007019671145902],
    },
}
EVIDENCE = {}


def restore_endpoint(env, case, shift=(0., 0., 0.), *, angular_velocity=None):
    """Map recorded world COM and velocity to native free-body state."""
    pose = CASES[case]
    body = env.model.body('R12').id
    if env.model.body_subtreemass[body] != env.model.body_mass[body]:
        raise ValueError('R12 gained massive descendants; review recorded COM conversion')
    rotation = np.asarray(pose['rotation'])
    com = np.asarray(pose['com'])+shift
    origin = com-rotation@env.model.body_ipos[body]
    quaternion_xyzw = Rotation.from_matrix(rotation).as_quat()
    set_free(env, 'R12', origin, quaternion_xyzw[[3, 0, 1, 2]])
    np.testing.assert_allclose(env.data.subtree_com[body], com, atol=1e-10)

    # Use the native Jacobian rather than assuming free-joint angular-velocity
    # coordinates. The trace velocities are world-frame velocities at the COM.
    joint = env.model.body_jntadr[body]
    dof = env.model.jnt_dofadr[joint]
    jacp = np.zeros((3, env.model.nv))
    jacr = np.zeros((3, env.model.nv))
    mujoco.mj_jacBodyCom(env.model, env.data, jacp, jacr, body)
    jacobian = np.vstack([jacp[:, dof:dof+6], jacr[:, dof:dof+6]])
    desired = np.r_[pose['linear_velocity'],
                    pose['angular_velocity'] if angular_velocity is None else angular_velocity]
    env.data.qvel[dof:dof+6] = np.linalg.solve(jacobian, desired)
    mujoco.mj_forward(env.model, env.data)
    return dict(recorded_case=case, recorded_episode=pose['episode'],
                recorded_source_run=SOURCE_RUN, restored_com=com.tolist(),
                restored_body_origin=origin.tolist(), native_inertial_offset=env.model.body_ipos[body].tolist(),
                desired_world_com_linear_velocity=desired[:3].tolist(),
                desired_world_angular_velocity=desired[3:].tolist())


class R07EdgePlacementTests(unittest.TestCase):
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

    def record(self, label, result, pose=None):
        ev = result['terminal_evidence']['R07-04']
        EVIDENCE[label] = dict(terminal=result['terminal'],
                               restoration=copy.deepcopy(pose), evidence=copy.deepcopy(ev))
        return ev

    def assert_recorded_edge_passes(self, case):
        pose = restore_endpoint(self.env, case)
        result = samples(self.observer)
        ev = self.record('recorded_case_'+str(case), result, pose)
        self.assertTrue(result['terminal'], ev)
        self.assertTrue(ev['location_ok'], ev)
        self.assertTrue(ev['checkout_com_inside'], ev)
        self.assertEqual(ev['placement_xy_basis'], 'r07_bottle_com_on_checkout')
        self.assertTrue(ev['partial_overhang_allowed'])
        self.assertTrue(ev['destination_support'], ev)
        self.assertTrue(ev['released'], ev)
        self.assertGreaterEqual(ev['hold_seconds'], 1.)
        self.assertEqual(ev['required_support_body'], 'R01')
        # Each real endpoint would fail the old full-AABB check at +Y.
        old_limit = ev['target_region'][1][1]+ev['placement_xy_tolerance_m']
        self.assertGreater(ev['object_bounds'][1][1], old_limit)

    def test_recorded_case_17_edge_pose_passes(self):
        self.assert_recorded_edge_passes(17)

    def test_recorded_case_20_edge_pose_passes(self):
        self.assert_recorded_edge_passes(20)

    def test_recorded_case_22_edge_pose_passes(self):
        self.assert_recorded_edge_passes(22)

    def test_com_outside_checkout_still_fails(self):
        pose = restore_endpoint(self.env, 17, shift=(0., 1.97-CASES[17]['com'][1], 0.))
        result = samples(self.observer)
        ev = self.record('com_outside_rejected', result, pose)
        self.assertFalse(ev['checkout_com_inside'], ev)
        self.assertFalse(ev['location_ok'], ev)
        self.assertFalse(result['terminal'], ev)

    def test_old_r02_wrong_counter_still_fails(self):
        original = np.asarray(CASES[17]['com'])
        pose = restore_endpoint(self.env, 17, shift=np.array([9.5, 2.2, original[2]-.02])-original)
        result = samples(self.observer)
        ev = self.record('old_r02_rejected', result, pose)
        self.assertFalse(ev['checkout_com_inside'], ev)
        self.assertFalse(ev['destination_support'], ev)
        self.assertFalse(result['terminal'], ev)

    def test_airborne_near_table_still_fails(self):
        pose = restore_endpoint(self.env, 17, shift=(0., 0., .02))
        result = samples(self.observer)
        ev = self.record('airborne_rejected', result, pose)
        self.assertTrue(ev['checkout_com_inside'], ev)
        self.assertFalse(ev['destination_support'], ev)
        self.assertFalse(result['terminal'], ev)

    def test_native_g1_hand_contact_still_prevents_release(self):
        set_free(self.env, 'R12', (1.54, 1.65, .9099))
        hand_geom = Geometry(self.env).ids('g1_right_wrist_yaw_link')[0]
        offset = np.array([1.54-.07, 1.65, 1.0299])-self.env.data.geom_xpos[hand_geom]
        joint = self.env.model.body_jntadr[self.env.model.body('g1_pelvis').id]
        address = self.env.model.jnt_qposadr[joint]
        self.env.data.qpos[address:address+3] += offset
        mujoco.mj_forward(self.env.model, self.env.data)
        result = samples(self.observer)
        ev = self.record('native_hand_contact_rejected', result)
        self.assertIn('right', ev['hand_sides'], ev)
        self.assertFalse(ev['released'], ev)
        self.assertFalse(result['terminal'], ev)

    def test_sustained_clear_rolling_still_fails(self):
        pose = restore_endpoint(self.env, 17, angular_velocity=(1., 0., 0.))
        result = samples(self.observer, last=40)
        ev = self.record('sustained_rolling_rejected', result, pose)
        self.assertTrue(ev['checkout_com_inside'], ev)
        self.assertTrue(ev['released'], ev)
        self.assertGreater(ev['angular_speed_rps'], .9)
        self.assertFalse(result['terminal'], ev)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path,
                        default=Path(__file__).parent/'r07-final-fixes-validation-20261119')
    args = parser.parse_args()
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(R07EdgePlacementTests)
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/'edge_placement_tests.log').write_text(stream.getvalue())
    report = {'success': result.wasSuccessful(), 'tests_run': result.testsRun,
              'failures': len(result.failures), 'errors': len(result.errors),
              'source_run': SOURCE_RUN,
              'method': 'Recorded COM+rotation converted with native inertia offset; measured world velocities mapped through native Jacobian; SceneEnv(robot=True), configure, actual solved MuJoCo contacts and production observer.',
              'scope': 'Controlled endpoint regression; no policy rollout and no contact, phase or observer-history injection.',
              'recorded_cases': CASES, 'evidence': EVIDENCE}
    (args.output_dir/'edge_placement.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print(stream.getvalue(), end='')
    print('Evidence:', args.output_dir/'edge_placement.json')
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
