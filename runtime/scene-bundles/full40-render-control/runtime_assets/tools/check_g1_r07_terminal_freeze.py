"""R07 physical deposit gates and runtime freeze regression; no robot run.

Small MuJoCo fixtures prove support/release/stability at the chosen counter.
Opening/acquisition history is explicitly synthetic in runtime-only checks;
these checks do not claim a robot-executed freezer-to-counter success.
"""
import copy
import unittest

import mujoco
import numpy as np

from check_g1_r01_terminal_freeze import fixture as runtime_fixture
from check_g1_scoring_observer import sample, set_free, toy
from g1_humanoidbench_teleop import hold_completed_scene, hold_terminal_result
from g1_scoring_observer import SceneScoringObserver
from g1_scoring_runtime import terminal_review_ready
from g1_sonic_demo import SceneReset


XML = '''<mujoco><worldbody><geom type="plane" size="5 5 .1"/>
 <body name="freezer_door" pos=".4 .4 0"><joint type="hinge"/>
  <geom type="box" pos=".2 0 .7" size=".2 .02 .7"/>
  <site name="freezer_door_grasp" pos=".35 -.05 .9"/>
 </body>
 <body name="R01" pos="2 2 .75">
  <geom name="checkout_top" type="box" size=".3 .25 .01"/>
 </body>
 <body name="old_counter" pos="3 2 .75"><geom type="box" size=".3 .25 .01"/></body>
 <body name="bottle" pos="2 3 1.0"><freejoint name="bottle_free"/>
  <geom type="cylinder" size=".04 .12" mass=".35"/>
 </body>
 <body name="g1_pelvis" pos="4 4 .8"/>
 <body name="g1_right_hand_palm_link" pos="4 4 1">
  <geom type="box" size=".03 .03 .03"/>
 </body>
 </worldbody></mujoco>'''


def physical_deposit(case='checkout', *, last_time=1.25):
    env = toy(XML, 'R07', ['freezer_door', 'bottle', 'R01'])
    env.scene = 'retail'
    env.task['checkout_placement'] = dict(support_geom='checkout_top')
    observer = SceneScoringObserver(env).start()
    positions = {'checkout': (2, 2, .8799), 'wrong_counter': (3, 2, .8799),
                 'airborne': (2, 2, 1.2), 'floor': (2, 2, .12),
                 'held': (2, 2, .8799), 'moving': (2, 2, .8799),
                 'spinning': (2, 2, .8799)}
    set_free(env, 'bottle', positions[case])
    if case == 'held':
        hand = env.model.body('g1_right_hand_palm_link').id
        env.model.body_pos[hand] = [2, 1.9301, .8799]
    if case in ('moving', 'spinning'):
        joint = env.model.joint('bottle_free').id
        offset = 3 if case == 'spinning' else 0
        env.data.qvel[env.model.jnt_dofadr[joint] + offset] = .5
    mujoco.mj_forward(env.model, env.data)
    result = None
    for at in np.arange(.05, last_time + .001, .05):
        result = sample(observer, float(at))
    return result


def proven_history(env, *, opened=True, acquired=True, transport=False):
    for pid, complete in [('R07-01', opened), ('R07-02', acquired),
                          ('R07-03', transport)]:
        env.template['phases'][pid]['complete'] = complete


def deposit_observation(env, physical):
    """Use real deposit evidence alongside explicitly synthetic prior history."""
    env.template['phases']['R07-04'] = copy.deepcopy(physical['phases']['R07-04'])
    for key in ('terminal', 'terminal_available', 'terminal_evidence', 'constraints_ok',
                'fatal_events', 'unavailable'):
        env.template[key] = copy.deepcopy(physical[key])


class R07FreezeTests(unittest.TestCase):
    def test_real_checkout_deposit_is_stable_supported_and_released(self):
        result = physical_deposit()
        final = result['terminal_evidence']['R07-04']
        self.assertTrue(result['terminal'], final)
        self.assertTrue(result['phases']['R07-04']['complete'])
        self.assertTrue(final['location_ok'])
        self.assertTrue(final['destination_support'])
        self.assertTrue(final['released'])
        self.assertGreaterEqual(final['hold_seconds'], final['required_hold_seconds'])

    def test_missing_above_freezes_for_review_without_granting_credit(self):
        physical = physical_deposit()
        with runtime_fixture('R07') as (env, panel, runtime):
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
            self.assertFalse(phases['R07-03']['complete'])
            self.assertEqual(phases['R07-03']['score'], 0.)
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
            self.assertEqual((runtime.observer.samples, runtime.observer.captures),
                             (samples, captures))

    def test_full_history_finishes_normally(self):
        physical = physical_deposit()
        with runtime_fixture('R07') as (env, panel, runtime):
            runtime.start()
            proven_history(env, transport=True)
            deposit_observation(env, physical)
            env.data.time = 1.5
            runtime.tick(force=True)
            self.assertTrue(runtime.finished)
            self.assertEqual(runtime.snapshot()['finish_reason'], 'completed')
            self.assertTrue(all(p['complete'] for p in runtime.snapshot()['phases']))

    def test_wrong_counter_unreleased_unstable_and_short_deposit_keep_running(self):
        cases = [('wrong_counter', 1.25), ('airborne', 1.25), ('floor', 1.25),
                 ('held', 1.25), ('moving', 1.25), ('spinning', 1.25), ('checkout', .5)]
        for case, last_time in cases:
            with self.subTest(case=case, last_time=last_time):
                physical = physical_deposit(case, last_time=last_time)
                self.assertFalse(physical['terminal'], physical['terminal_evidence'])
                with runtime_fixture('R07') as (env, panel, runtime):
                    runtime.start()
                    proven_history(env)
                    deposit_observation(env, physical)
                    env.data.time = 1.5
                    runtime.tick(force=True)
                    self.assertFalse(runtime.finished)

    def test_checkout_goal_without_opening_or_pickup_keeps_running(self):
        physical = physical_deposit()
        for opened, acquired in [(False, False), (False, True), (True, False)]:
            with self.subTest(opened=opened, acquired=acquired), \
                    runtime_fixture('R07') as (env, panel, runtime):
                runtime.start()
                proven_history(env, opened=opened, acquired=acquired)
                deposit_observation(env, physical)
                env.data.time = 1.5
                runtime.tick(force=True)
                self.assertFalse(runtime.finished)

    def test_review_gate_never_bypasses_validity_goal_or_required_history(self):
        base = dict(task_id='R07', execution_valid=True, constraints_ok=True,
                    terminated=False, terminal=True, terminal_available=True,
                    unavailable=[], phases=[dict(id='R07-01', complete=True),
                        dict(id='R07-02', complete=True), dict(id='R07-03', complete=False),
                        dict(id='R07-04', complete=True)])
        self.assertTrue(terminal_review_ready(base))
        for key, value in [('execution_valid', False), ('constraints_ok', False),
                           ('terminated', True), ('terminal', False),
                           ('terminal_available', False), ('task_id', 'R08'),
                           ('unavailable', [dict(required=True)])]:
            with self.subTest(key=key):
                self.assertFalse(terminal_review_ready(dict(base, **{key: value})))
        for index in (0, 1, 3):
            for state in (False, None):
                with self.subTest(index=index, state=state):
                    row = copy.deepcopy(base)
                    row['phases'][index]['complete'] = state
                    self.assertFalse(terminal_review_ready(row))
        for key in ('execution_valid', 'constraints_ok', 'terminated', 'terminal',
                    'terminal_available'):
            row = copy.deepcopy(base)
            row.pop(key)
            self.assertFalse(terminal_review_ready(row))
        for state in (True, None):
            row = copy.deepcopy(base)
            row['phases'][2]['complete'] = state
            self.assertFalse(terminal_review_ready(row))

    def test_fatal_and_system_invalid_end_without_pending_review(self):
        for invalid in (False, True):
            with self.subTest(invalid=invalid), runtime_fixture('R07') as (env, panel, runtime):
                runtime.start()
                proven_history(env)
                deposit_observation(env, physical_deposit())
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


if __name__ == '__main__':
    unittest.main(verbosity=2)
