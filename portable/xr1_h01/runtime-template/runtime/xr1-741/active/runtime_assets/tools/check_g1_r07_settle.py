"""R07 bounded angular-spike checks with genuine MuJoCo support contacts.

Controlled poses and qvel fixtures test measurement timing, not robot control.
No DDS, viewer, policy, or existing collection process is started.
"""
import unittest

import mujoco
import numpy as np

from check_g1_r07_terminal_freeze import XML
from check_g1_scoring_observer import sample, set_free, toy
from g1_scoring_observer import SceneScoringObserver


def fixture():
    env = toy(XML, 'R07', ['freezer_door', 'bottle', 'R01'], goals=dict(placement={
        'R01': dict(local_min=[-.28, -.23, .01], local_max=[.28, .23, .61])}))
    env.scene = 'retail'
    env.task['checkout_placement'] = dict(support_geom='checkout_top')
    observer = SceneScoringObserver(env).start()
    return env, observer


def measure(env, observer, at, *, omega=0., speed=0., case='normal'):
    position = (2, 2, .8799)
    if case == 'support_loss':
        position = (2, 2, .9198)  # Still in the original height tolerance, airborne.
    elif case == 'location_loss':
        position = (2.32, 2, .8799)  # Real edge support, COM outside authored range.
    set_free(env, 'bottle', position)
    hand = env.model.body('g1_right_hand_palm_link').id
    env.model.body_pos[hand] = ([2, 1.9301, .8799] if case == 'release_loss' else [4, 4, 1])
    joint = env.model.joint('bottle_free').id
    dof = env.model.jnt_dofadr[joint]
    env.data.qvel[dof] = speed
    env.data.qvel[dof+5] = omega
    mujoco.mj_forward(env.model, env.data)
    return sample(observer, at)


class R07SettleTests(unittest.TestCase):
    def assert_same_hold(self, result):
        phase = result['phases']['R07-04']
        terminal = result['terminal_evidence']['R07-04']
        self.assertAlmostEqual(phase['evidence']['hold_seconds'], terminal['hold_seconds'])
        self.assertAlmostEqual(phase['evidence']['angular_gap_s'], terminal['angular_gap_s'])
        self.assertEqual(phase['complete'], result['terminal'])
        return phase['evidence'], terminal

    def test_periodic_single_sample_spikes_preserve_but_never_credit_time(self):
        env, observer = fixture()
        measure(env, observer, 0.)
        credited = 0.
        for tick in range(1, 30):
            spike = tick % 5 == 0
            result = measure(env, observer, tick*.06, omega=.285 if spike else 0.)
            phase, terminal = self.assert_same_hold(result)
            if spike:
                self.assertFalse(phase['current'])
                self.assertFalse(result['terminal'])
                self.assertAlmostEqual(phase['credited_hold_seconds_this_sample'], 0.)
                self.assertAlmostEqual(phase['hold_seconds'], credited)
                self.assertAlmostEqual(phase['angular_gap_s'], .06)
            else:
                credited += .06
                self.assertAlmostEqual(phase['hold_seconds'], credited)
            if result['terminal']:
                self.assertGreaterEqual(credited, 1.)
                self.assertGreater(tick*.06, credited)
                break
        else:
            self.fail('Isolated bounded angular spikes prevented a stable deposit')

    def test_continuous_slow_spin_exceeds_gap_and_large_spin_resets_immediately(self):
        for omega in (.285, .5):
            with self.subTest(omega=omega):
                env, observer = fixture()
                for tick in range(6):
                    result = measure(env, observer, tick*.06)
                before = result['terminal_evidence']['R07-04']['hold_seconds']
                self.assertGreater(before, 0.)
                for tick in range(6, 35):
                    result = measure(env, observer, tick*.06, omega=omega)
                    phase, terminal = self.assert_same_hold(result)
                    self.assertFalse(result['terminal'])
                    self.assertFalse(phase['current'])
                    if omega == .5 or tick >= 7:
                        self.assertEqual(phase['hold_seconds'], 0.)
                    else:
                        self.assertAlmostEqual(phase['hold_seconds'], before)

    def test_loss_of_release_support_location_or_linear_stability_erases_hold(self):
        for case in ('release_loss', 'support_loss', 'location_loss', 'linear_motion'):
            with self.subTest(case=case):
                env, observer = fixture()
                for tick in range(6):
                    result = measure(env, observer, tick*.06)
                self.assertGreater(result['terminal_evidence']['R07-04']['hold_seconds'], 0.)
                result = measure(env, observer, .36, case=case, speed=.1 if case == 'linear_motion' else 0.)
                phase, terminal = self.assert_same_hold(result)
                self.assertEqual(phase['hold_seconds'], 0.)
                self.assertEqual(phase['angular_gap_s'], 0.)
                self.assertFalse(result['terminal'])
                self.assertFalse(phase['settle_sample_eligible'])
                if case == 'release_loss':
                    self.assertFalse(phase['released'])
                elif case == 'support_loss':
                    self.assertTrue(phase['location_ok'])
                    self.assertFalse(phase['destination_support'])
                elif case == 'location_loss':
                    self.assertFalse(phase['location_ok'])
                result = measure(env, observer, .42)
                self.assertAlmostEqual(result['terminal_evidence']['R07-04']['hold_seconds'], .06)

    def test_sample_clock_gap_erases_previous_hold_without_crediting_unseen_time(self):
        env, observer = fixture()
        for tick in range(6):
            result = measure(env, observer, tick*.06)
        self.assertGreater(result['terminal_evidence']['R07-04']['hold_seconds'], 0.)
        result = measure(env, observer, .6)
        phase, terminal = self.assert_same_hold(result)
        self.assertTrue(phase['current'])
        self.assertFalse(phase['settle_timing_sample_available'])
        self.assertEqual(phase['hold_seconds'], 0.)
        self.assertFalse(result['terminal'])
        result = measure(env, observer, .66)
        self.assertAlmostEqual(result['terminal_evidence']['R07-04']['hold_seconds'], .06)

    def test_spike_after_a_completed_hold_cannot_complete_until_genuinely_stable_again(self):
        env, observer = fixture()
        for tick in range(19):
            result = measure(env, observer, tick*.06)
        self.assertTrue(result['terminal'])
        previous = result['terminal_evidence']['R07-04']['hold_seconds']
        result = measure(env, observer, 1.14, omega=.285)
        phase, terminal = self.assert_same_hold(result)
        self.assertFalse(result['terminal'])
        self.assertAlmostEqual(phase['hold_seconds'], previous)
        result = measure(env, observer, 1.2)
        self.assertTrue(result['terminal'])

    def test_start_clears_both_phase_and_terminal_gap_state(self):
        env, observer = fixture()
        for tick in range(6):
            measure(env, observer, tick*.06)
        result = measure(env, observer, .36, omega=.285)
        self.assertGreater(result['terminal_evidence']['R07-04']['angular_gap_s'], 0.)
        observer.start()
        result = measure(env, observer, .42)
        phase, terminal = self.assert_same_hold(result)
        self.assertEqual(phase['hold_seconds'], 0.)
        self.assertEqual(phase['angular_gap_s'], 0.)


if __name__ == '__main__':
    unittest.main(verbosity=2)
