"""R06 checkout-overhang and freeze regressions, using native CPU contacts.

The small MuJoCo endpoint fixture solves real contact forces; it does not inject
contacts or observer history. Runtime-only tests explicitly synthesize prior
grip/lift history and bind the measured endpoint evidence. No controller, UI,
DDS, GPU renderer or policy rollout is started.
"""
import argparse
import copy
import hashlib
import io
import json
from pathlib import Path
import unittest

import mujoco
import numpy as np

from check_g1_r01_terminal_freeze import fixture as runtime_fixture
from check_g1_scoring_observer import sample, set_free, toy
from humanoidbench.execution.geometry import Geometry
from g1_humanoidbench_teleop import hold_completed_scene, hold_terminal_result
from g1_scoring_observer import SceneScoringObserver
from g1_scoring_runtime import terminal_review_ready
from g1_sonic_demo import SceneReset


EVIDENCE = {}
XML = '''<mujoco><option timestep=".002"/><worldbody>
 <geom name="floor" type="plane" size="5 5 .1"/>
 <body name="R01" pos="2 2 .75">
  <geom name="checkout_top" type="box" size=".3 .25 .01"/>
  <body name="checkout_attachment" pos=".55 0 0">
   <geom name="checkout_attachment_top" type="box" size=".15 .15 .01"/>
  </body>
 </body>
 <body name="wrong_counter" pos="3.5 2 .75">
  <geom name="wrong_counter_top" type="box" size=".3 .25 .01"/>
 </body>
 <body name="R07" pos="2 3 0"><freejoint name="basket_free"/>
  <geom name="basket_bottom" type="box" pos="0 0 .02" size=".22 .16 .02" mass=".6"/>
  <geom name="basket_wall_left" type="box" pos="-.21 0 .12" size=".01 .16 .1" mass=".1"/>
  <geom name="basket_wall_right" type="box" pos=".21 0 .12" size=".01 .16 .1" mass=".1"/>
  <body name="basket_handle" pos="0 0 .22">
   <joint name="basket_handle_hinge" type="hinge" axis="0 1 0" limited="true" range="-1.5 1.5" damping=".1"/>
   <geom name="basket_handle_bar" type="box" pos="-.25 0 .155" size=".25 .02 .015" mass=".08"/>
   <site name="basket_handle_grasp" pos="-.25 0 .155"/>
  </body>
 </body>
 <body name="g1_pelvis" pos="4 4 .8"/>
 <body name="g1_right_hand_palm_link" pos="4 4 1">
  <geom name="right_hand" type="box" size=".03 .03 .03"/>
 </body>
 </worldbody></mujoco>'''


def physical_deposit(case='edge', *, last_time=1.25):
    xml = XML
    if case == 'folded_handle_only':
        # A controlled locked-folded endpoint makes the handle truly carry the
        # weight, rather than merely touching while its hinge accelerates.
        xml = xml.replace('   <joint name="basket_handle_hinge" type="hinge" axis="0 1 0" limited="true" range="-1.5 1.5" damping=".1"/>', '')
    env = toy(xml, 'R06', ['R07', 'R01'], goals={'placement': {'R01': {
        'local_min': [-.3, -.25, .01], 'local_max': [.3, .25, .61],
        'support_geom': 'checkout_top'}}})
    env.scene = 'retail'
    env.task['checkout_placement'] = dict(support_geom='checkout_top')
    env.catalog = {'movable': [{'id': 'R07', 'handle_site': 'basket_handle_grasp'}]}
    observer = SceneScoringObserver(env).start()
    positions = {'edge': (2, 1.82, .7599), 'center': (2, 2, .7599),
                 'wrong_counter': (3.5, 2, .7599), 'floor': (2, 2, -.0001),
                 'airborne': (2, 2, 1.1), 'held': (2, 1.82, .7599),
                 'moving': (2, 1.82, .7599), 'spinning': (2, 1.82, .7599),
                 'attachment': (2.55, 2, .7599), 'handle_only': (2.55, 2, .3999),
                 'folded_handle_only': (2.55, 2, 0)}
    set_free(env, 'R07', positions[case])
    if case == 'folded_handle_only':
        # Put a folded handle corner on the actual top while the basket base
        # stays above/outside it. The whole-object bottom remains at top height,
        # so only checking location/normal/load would accept this false deposit.
        env.model.body_quat[env.model.body('basket_handle').id] = [np.cos(-.79/2), 0, np.sin(-.79/2), 0]
        mujoco.mj_forward(env.model, env.data)
        handle_lo = Geometry(env).geom_bounds(env.model.geom('basket_handle_bar').id)[0]
        set_free(env, 'R07', (2.55, 2, .76 - handle_lo[2] - .0001))
    if case == 'held':
        env.model.body_pos[env.model.body('g1_right_hand_palm_link').id] = [2, 1.82, .8098]
    if case in ('moving', 'spinning'):
        dof = env.model.jnt_dofadr[env.model.joint('basket_free').id]
        env.data.qvel[dof + (3 if case == 'spinning' else 0)] = .5
    mujoco.mj_forward(env.model, env.data)
    result = None
    for at in np.arange(.05, last_time + .001, .05):
        result = sample(observer, float(at))
    final = copy.deepcopy(result['terminal_evidence']['R06-04'])
    contacts = []
    for index, contact in enumerate(env.data.contact):
        force = np.zeros(6)
        mujoco.mj_contactForce(env.model, env.data, index, force)
        contacts.append(dict(geom1=env.model.geom(contact.geom1).name,
                             geom2=env.model.geom(contact.geom2).name,
                             position=contact.pos.tolist(), normal_force_n=float(force[0])))
    EVIDENCE[case + '_hold_' + str(last_time)] = dict(
        terminal=result['terminal'], evidence=final,
        solved_contacts=contacts)
    return result


def proven_history(env, *, grip=True, lifted=True, transport=False):
    for pid, complete in [('R06-01', grip), ('R06-02', lifted), ('R06-03', transport)]:
        env.template['phases'][pid]['complete'] = complete


def deposit_observation(env, physical):
    env.template['phases']['R06-04'] = copy.deepcopy(physical['phases']['R06-04'])
    for key in ('terminal', 'terminal_available', 'terminal_evidence', 'constraints_ok',
                'fatal_events', 'unavailable'):
        env.template[key] = copy.deepcopy(physical[key])


class R06EdgePlacementTests(unittest.TestCase):
    def test_overhang_with_real_bottom_tabletop_load_passes(self):
        physical = physical_deposit()
        ev = physical['terminal_evidence']['R06-04']
        self.assertTrue(physical['terminal'], ev)
        self.assertTrue(physical['phases']['R06-04']['complete'])
        self.assertTrue(ev['location_ok'], ev)
        self.assertTrue(ev['destination_support'], ev)
        self.assertTrue(ev['released'], ev)
        self.assertTrue(ev['stable'], ev)
        self.assertTrue(ev['partial_overhang_allowed'], ev)
        self.assertEqual(ev['placement_policy'], 'r06_stable_checkout_support_v1')
        self.assertEqual(ev['placement_xy_basis'], 'basket/actual_checkout_tabletop_overlap')
        self.assertEqual(ev['required_tabletop_geom'], 'checkout_top')
        self.assertGreaterEqual(ev['hold_seconds'], 1.)
        self.assertLess(ev['object_bounds'][0][1],
                        ev['target_region'][0][1] - ev['placement_xy_tolerance_m'])
        self.assertGreater(ev['destination_support_force_n'], .05)
        self.assertGreaterEqual(ev['destination_support_force_n'],
                                ev['required_destination_support_force_n'])

    def test_center_deposit_still_passes(self):
        physical = physical_deposit('center')
        self.assertTrue(physical['terminal'], physical['terminal_evidence'])

    def test_wrong_support_unreleased_motion_and_short_hold_are_rejected(self):
        cases = [('wrong_counter', 1.25), ('floor', 1.25), ('airborne', 1.25),
                 ('held', 1.25), ('moving', 1.25), ('spinning', 1.25),
                 ('attachment', 1.25), ('handle_only', 1.25),
                 ('folded_handle_only', 1.25), ('edge', .5)]
        for case, last_time in cases:
            with self.subTest(case=case, last_time=last_time):
                physical = physical_deposit(case, last_time=last_time)
                ev = physical['terminal_evidence']['R06-04']
                self.assertFalse(physical['terminal'], ev)
                self.assertFalse(physical['phases']['R06-04']['complete'], ev)
                if case == 'held':
                    self.assertFalse(ev['released'], ev)
                if case in ('wrong_counter', 'floor', 'airborne', 'attachment',
                            'handle_only', 'folded_handle_only'):
                    self.assertFalse(ev['destination_support'], ev)
                if case in ('attachment', 'handle_only', 'folded_handle_only'):
                    self.assertTrue(EVIDENCE[case + '_hold_' + str(last_time)]['solved_contacts'])
                if case == 'folded_handle_only':
                    self.assertTrue(ev['location_ok'], ev)
                    contacts = EVIDENCE[case + '_hold_' + str(last_time)]['solved_contacts']
                    self.assertTrue(any({c['geom1'], c['geom2']} ==
                                        {'basket_handle_bar', 'checkout_top'} for c in contacts))
                    self.assertGreater(sum(c['normal_force_n'] for c in contacts),
                                       ev['required_destination_support_force_n'])
                with runtime_fixture('R06') as (env, _, runtime):
                    runtime.start()
                    proven_history(env)
                    deposit_observation(env, physical)
                    env.data.time = 1.5
                    runtime.tick(force=True)
                    self.assertFalse(runtime.finished)

    def test_missing_above_freezes_for_review_without_phase_credit(self):
        physical = physical_deposit()
        with runtime_fixture('R06') as (env, _, runtime):
            runtime.start()
            proven_history(env)
            deposit_observation(env, physical)
            env.data.time = 1.5
            runtime.tick(force=True)
            result = runtime.snapshot()
            self.assertTrue(runtime.finished)
            self.assertEqual(result['finish_reason'], 'terminal_pending_review')
            self.assertEqual(result['status'], 'record_review')
            phases = {p['id']: p for p in result['phases']}
            self.assertFalse(phases['R06-03']['complete'])
            self.assertEqual(phases['R06-03']['score'], 0.)
            self.assertIsNone(result['official_score'])
            self.assertTrue(hold_terminal_result(object(), False, runtime))
            runtime.mark_execution_frozen()
            self.assertTrue(runtime.snapshot()['execution_frozen'])
            frozen_time, frozen_steps = env.data.time, env.steps
            samples, captures = runtime.observer.samples, runtime.observer.captures
            calls = []

            def pump(status):
                calls.append(status)
                if len(calls) == 3:
                    raise SceneReset()

            with self.assertRaises(SceneReset):
                hold_completed_scene(pump, runtime, sleep=lambda _: None)
            runtime.tick(force=True)
            runtime.capture_step()
            self.assertEqual(calls, ['benchmark_finished'] * 3)
            self.assertEqual((env.data.time, env.steps), (frozen_time, frozen_steps))
            self.assertEqual((runtime.observer.samples, runtime.observer.captures), (samples, captures))
            EVIDENCE['runtime_review'] = dict(finish_reason=result['finish_reason'],
                status=result['status'], missing_transport_score=phases['R06-03']['score'],
                official_score=result['official_score'], frozen_time=frozen_time,
                frozen_steps=frozen_steps, rubric_version=result['rubric_version'],
                rubric_sha256=result['rubric_sha256'], terminal_rule=result['terminal_rule'])

    def test_full_history_finishes_normally(self):
        with runtime_fixture('R06') as (env, _, runtime):
            runtime.start()
            proven_history(env, transport=True)
            deposit_observation(env, physical_deposit())
            env.data.time = 1.5
            runtime.tick(force=True)
            self.assertTrue(runtime.finished)
            self.assertEqual(runtime.snapshot()['finish_reason'], 'completed')

    def test_review_never_bypasses_validity_goal_availability_or_required_history(self):
        base = dict(task_id='R06', execution_valid=True, constraints_ok=True,
                    terminated=False, terminal=True, terminal_available=True,
                    unavailable=[], phases=[dict(id='R06-01', complete=True),
                        dict(id='R06-02', complete=True), dict(id='R06-03', complete=False),
                        dict(id='R06-04', complete=True)])
        self.assertTrue(terminal_review_ready(base))
        for key, value in [('execution_valid', False), ('constraints_ok', False),
                           ('terminated', True), ('terminal', False),
                           ('terminal_available', False), ('task_id', 'R08'),
                           ('unavailable', [dict(required=True)])]:
            with self.subTest(key=key):
                self.assertFalse(terminal_review_ready(dict(base, **{key: value})))
        for key in ('execution_valid', 'constraints_ok', 'terminated', 'terminal', 'terminal_available'):
            row = copy.deepcopy(base)
            row.pop(key)
            self.assertFalse(terminal_review_ready(row))
        for index in (0, 1, 3):
            for state in (False, None):
                row = copy.deepcopy(base)
                row['phases'][index]['complete'] = state
                self.assertFalse(terminal_review_ready(row))
        for state in (True, None):
            row = copy.deepcopy(base)
            row['phases'][2]['complete'] = state
            self.assertFalse(terminal_review_ready(row))

    def test_missing_grip_or_lift_or_required_sensor_keeps_runtime_running(self):
        physical = physical_deposit()
        for grip, lifted, unavailable in [(False, True, False), (True, False, False),
                                         (False, False, False), (True, True, True)]:
            with self.subTest(grip=grip, lifted=lifted, unavailable=unavailable), \
                    runtime_fixture('R06') as (env, _, runtime):
                runtime.start()
                proven_history(env, grip=grip, lifted=lifted)
                deposit_observation(env, physical)
                if unavailable:
                    env.template['unavailable'] = [dict(code='missing_contact', required=True)]
                env.data.time = 1.5
                runtime.tick(force=True)
                self.assertFalse(runtime.finished)

    def test_fatal_and_invalid_execution_never_become_review_success(self):
        physical = physical_deposit()
        for invalid in (False, True):
            with self.subTest(invalid=invalid), runtime_fixture('R06') as (env, _, runtime):
                runtime.start()
                proven_history(env)
                deposit_observation(env, physical)
                if invalid:
                    env.template['valid'] = False
                else:
                    env.template['fatal_events'] = [dict(code='fall', message='fixture fall')]
                env.data.time = 1.5
                runtime.tick(force=True)
                self.assertTrue(runtime.finished)
                result = runtime.snapshot()
                self.assertNotEqual(result['finish_reason'], 'terminal_pending_review')
                self.assertEqual(result['status'], 'invalid' if invalid else 'failed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path,
                        default=Path(__file__).parent / 'r06-edge-placement-validation-20261123')
    args = parser.parse_args()
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(R06EdgePlacementTests)
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'tests.log').write_text(stream.getvalue())
    report = dict(success=result.wasSuccessful(), tests_run=result.testsRun,
                  failures=len(result.failures), errors=len(result.errors),
                  method=__doc__, evidence=EVIDENCE)
    here = Path(__file__).resolve().parent
    report['source_sha256'] = {name: hashlib.sha256((here / name).read_bytes()).hexdigest()
        for name in ['check_g1_r06_edge_placement.py', 'g1_scoring_observer.py',
                     'g1_scoring_runtime.py', 'g1_task_scoring.py',
                     'configs/g1_task_scoring_rubric_20261123_r06_stable_checkout.json',
                     'configs/g1_task_scoring_thresholds_20261123_r06_stable_checkout.json']}
    (args.output_dir / 'result.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(stream.getvalue(), end='')
    print('Evidence:', args.output_dir / 'result.json')
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
