"""R08 single optical-hit scoring using real MuJoCo ray intersections.

Controlled poses exercise the production observer and actual scanner optics.
This is a predicate regression, not an autonomous robot execution claim.
"""
import argparse
import copy
import io
import json
from pathlib import Path
import sys
import unittest

import mujoco
import numpy as np

ROOT = Path('/home/wbc/projects/humanoidbench')
sys.path.insert(0, str(ROOT))
from check_g1_scoring_observer import sample, set_free, toy
from g1_scoring_observer import SceneScoringObserver


GOAL = json.loads((ROOT/'scenes/retail/task40_authoring.json').read_text())['goals']['R08']['barcode_scan']
EVIDENCE = {}
HALF = 2**-.5
DOWN = (HALF, 0, HALF, 0)
UP = (HALF, 0, -HALF, 0)
BOX = np.array([1.55, 1.5, .75])
INITIAL = (.95, 1., .7501)
HAND_AWAY = (3.5, 3.5, 1.4)

XML = '''<mujoco><option timestep=".002"/><default>
 <geom group="2" friction=".85 .015 .002" solref=".008 1"/>
 </default><worldbody>
 <geom type="plane" size="4 4 .1"/>
 <body name="table" pos="1.3 1.3 .7"><geom type="box" size=".8 .6 .05"/></body>
 <body name="R_scanner" pos=".95 1 .7501"><freejoint/>
  <inertial mass=".38" pos="-.02 0 .105" diaginertia=".002 .0027 .0014"/>
  <geom name="scanner_foot" type="box" pos="-.025 0 .0125" size=".04 .04 .0125"/>
  <geom name="scanner_grip" type="box" pos="-.025 0 .105" size=".024 .022 .07"/>
  <geom name="scanner_head" type="box" pos=".02 0 .195" size=".09 .047 .037"/>
  <site name="R_scanner_grasp" pos="-.025 0 .115" size=".008"/>
 </body>
 <body name="R_barcode_box" pos="1.55 1.5 .75"><freejoint/>
  <geom name="barcode_box" type="box" pos="0 0 .065" size=".17 .14 .065" mass=".325"/>
 </body>
 <body name="occluder" pos="3.5 3.5 .4"><geom type="box" size=".06 .06 .01"/></body>
 <body name="g1_pelvis" pos="3 3 .8"/>
 <body name="g1_right_hand_palm_link" pos="3.5 3.5 1.4">
  <geom name="hand_contact" type="box" size=".03 .02 .025"/>
 </body>
 </worldbody></mujoco>'''


def fixture():
    env = toy(XML, 'R08', ['R_scanner', 'R_barcode_box'],
              goals={'barcode_scan': copy.deepcopy(GOAL)})
    env.scene = 'retail'
    observer = SceneScoringObserver(env).start()
    sample(observer, 0.)
    return env, observer


def move(env, position, quaternion=(1., 0., 0., 0.), held=True):
    set_free(env, 'R_scanner', position, quaternion)
    scanner = env.model.body('R_scanner').id
    rotation = env.data.xmat[scanner].reshape(3, 3)
    # A 0.1 mm compression between the actual grip and palm proxies produces
    # solver contact force; contact sets and observer evidence are never mocked.
    palm = (np.asarray(position) + rotation @ np.array([-.025, 0., .105])
            + [0., .0419, 0.]) if held else HAND_AWAY
    env.model.body_pos[env.model.body('g1_right_hand_palm_link').id] = palm
    mujoco.mj_forward(env.model, env.data)


def scan_pose(env, *, offset=(0., 0.), distance=.25, quaternion=DOWN, held=True):
    scanner = env.model.body('R_scanner').id
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, np.asarray(quaternion, dtype=float))
    rotation = rotation.reshape(3, 3)
    origin = BOX + np.array(GOAL['barcode_center']) + [*offset, distance]
    move(env, origin - rotation @ np.array(GOAL['optical_origin']), quaternion, held)


def ticks(observer, first, last):
    result = None
    for tick in range(first, last+1):
        result = sample(observer, tick*.05)
    return result


class R08BarcodeTests(unittest.TestCase):
    def test_initial_horizontal_scanner_cannot_complete(self):
        _, observer = fixture()
        result = ticks(observer, 1, 25)
        self.assertFalse(result['terminal'])
        ev = result['terminal_evidence']['R08-01']
        self.assertFalse(ev['aligned'])
        self.assertFalse(ev['scan_latched'])
        EVIDENCE['initial_rejected'] = ev

    def test_first_optical_hit_completes_without_acquisition_or_hand_contact(self):
        env, observer = fixture()
        scan_pose(env, held=False)
        result = sample(observer, .05)
        ev = result['terminal_evidence']['R08-01']
        self.assertTrue(result['terminal'], result)
        self.assertEqual(list(result['phases']), ['R08-01'])
        self.assertTrue(result['phases']['R08-01']['complete'])
        self.assertTrue(ev['aligned'] and ev['scan_latched'] and ev['line_of_sight'], ev)
        self.assertEqual(ev['successful_read']['barcode_value'], 'HB-R11-20261121')
        self.assertEqual(ev['successful_read']['dwell_s'], 0.)
        self.assertEqual(ev['required_scan_dwell_s'], 0.)
        self.assertEqual(ev['required_hold_seconds'], 0.)
        self.assertEqual(ev['first_hit_body'], 'R_barcode_box')
        self.assertEqual(ev['completion_policy'], 'optical_hit')
        self.assertFalse(observer._seen['R_scanner']['hand_contact_seen'])
        EVIDENCE['first_hit_without_hand_or_acquisition'] = ev

    def test_hit_remains_successful_after_scanner_points_away(self):
        env, observer = fixture()
        scan_pose(env, held=False)
        self.assertTrue(sample(observer, .05)['terminal'])
        scan_pose(env, offset=(.18, 0), held=False)
        result = sample(observer, .1)
        ev = result['terminal_evidence']['R08-01']
        self.assertTrue(result['terminal'])
        self.assertFalse(ev['aligned'])
        self.assertTrue(ev['scan_latched'])
        self.assertEqual(ev['successful_read']['read_sim_time_s'], .05)
        EVIDENCE['latched_after_aim_lost'] = ev

    def test_two_millisecond_hit_between_phase_samples_is_captured(self):
        env, observer = fixture()
        scan_pose(env, held=False)
        env.data.time = .002
        observer.capture_step()
        scan_pose(env, offset=(.18, 0), held=False)
        env.data.time = .004
        observer.capture_step()
        result = sample(observer, .05)
        ev = result['terminal_evidence']['R08-01']
        self.assertTrue(result['terminal'], result)
        self.assertFalse(ev['aligned'])
        self.assertEqual(ev['successful_read']['read_sim_time_s'], .002)
        self.assertEqual(ev['successful_read']['dwell_s'], 0.)
        EVIDENCE['transient_physics_step_hit'] = ev

    def test_wrong_face_miss_range_and_occlusion_still_rejected(self):
        for condition, expected in [('wrong_face', 'backface_or_incidence'),
                                    ('miss', 'label_miss'), ('far', 'range'),
                                    ('too_near', 'range'),
                                    ('occluded', 'occluded_or_no_box')]:
            with self.subTest(condition=condition):
                env, observer = fixture()
                kwargs = {'held': False}
                if condition == 'wrong_face':
                    kwargs['quaternion'] = UP
                elif condition == 'miss':
                    kwargs['offset'] = (.18, 0.)
                elif condition == 'far':
                    kwargs['distance'] = .70
                elif condition == 'too_near':
                    kwargs['distance'] = .02
                scan_pose(env, **kwargs)
                if condition == 'occluded':
                    env.model.body_pos[env.model.body('occluder').id] = (
                        BOX + np.asarray(GOAL['barcode_center']) + [0, 0, .12])
                    mujoco.mj_forward(env.model, env.data)
                result = ticks(observer, 1, 25)
                ev = result['terminal_evidence']['R08-01']
                self.assertFalse(result['terminal'], result)
                self.assertFalse(ev['scan_latched'], ev)
                self.assertEqual(ev['rejection'], expected, ev)
                EVIDENCE[condition+'_rejected'] = ev

    def test_scan_is_not_blocked_by_unobserved_contact(self):
        env, observer = fixture()
        scan_pose(env, held=False)
        # Camera visibility of contacts is irrelevant to the optical sensor.
        observer._hidden_contact_objects = {'R_scanner'}
        ok, evidence = observer._evaluate(observer.rules[0])
        self.assertTrue(ok, evidence)
        self.assertTrue(evidence['scan_latched'])

    def test_start_after_episode_reset_clears_successful_read(self):
        env, observer = fixture()
        scan_pose(env, held=False)
        self.assertTrue(sample(observer, .05)['terminal'])
        move(env, INITIAL, held=False)
        env.data.time = 0.
        observer.start()
        result = ticks(observer, 0, 20)
        self.assertFalse(result['terminal'], result)
        self.assertFalse(result['terminal_evidence']['R08-01']['scan_latched'])
        self.assertIsNone(result['terminal_evidence']['R08-01']['successful_read'])

    def test_robot_fall_remains_a_failure(self):
        env, observer = fixture()
        env.model.body_pos[env.model.body('g1_pelvis').id, 2] = .2
        scan_pose(env, held=False)
        result = sample(observer, .05)
        self.assertTrue(result['terminal'])
        self.assertTrue(any(event['code'] == 'fall' for event in result['fatal_events']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path,
                        default=ROOT/'artifacts/task_expansion_20261121/r11_scorer')
    args = parser.parse_args()
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(R08BarcodeTests)
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/'tests.log').write_text(stream.getvalue())
    (args.output_dir/'evidence.json').write_text(json.dumps({
        'success': result.wasSuccessful(), 'tests_run': result.testsRun,
        'failures': len(result.failures), 'errors': len(result.errors),
        'method': 'production SceneScoringObserver, real optical rays, single-hit and transient physics-cadence tests',
        'scope': 'controlled scoring predicates; no robot controller/policy execution',
        'evidence': EVIDENCE}, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    print(stream.getvalue(), end='')
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
