"""Native-contact filtering is read-only and never treats hidden grip as release."""
from unittest.mock import patch
import unittest

import mujoco
import numpy as np

from check_g1_contact_scope import XML
from check_g1_scoring_observer import toy, fingerprint, sample
from g1_scoring_observer import SceneScoringObserver


class Visibility:
    camera_names = ('ego_view', 'left_wrist', 'right_wrist')

    def __init__(self, show):
        self.show = show

    def mask(self, data, points):
        return np.asarray([self.show(p) for p in points], dtype=bool)


class CameraContactScopeTests(unittest.TestCase):
    def fixture(self, show):
        env = toy(XML, 'H05', ['box', 'table'])
        ob = SceneScoringObserver(env).start()
        ob._contact_visibility = Visibility(show)
        return env, ob

    def test_hidden_contact_force_is_never_queried(self):
        env, ob = self.fixture(lambda p: p[0] > 1.)
        before = fingerprint(env)
        called = []
        native = mujoco.mj_contactForce
        def force(m, d, index, result):
            called.append(index)
            return native(m, d, index, result)
        with patch('g1_scoring_observer.mujoco.mj_contactForce', force):
            ob._contacts()
        self.assertTrue(called)
        self.assertTrue(all(env.data.contact[i].pos[0] > 1. for i in called))
        self.assertIn('box', ob._hidden_contact_objects)
        self.assertEqual(ob._contact_scope['policy'], 'camera_frusta_union')
        self.assertGreater(ob._contact_scope['outside_camera_contacts_skipped'], 0)
        self.assertEqual(fingerprint(env), before)

    def test_hidden_grip_cannot_turn_into_released_success(self):
        env, ob = self.fixture(lambda p: p[1] > -.02)
        result = sample(ob, .05)
        self.assertIn('box', ob._hidden_contact_objects)
        self.assertFalse(result['phases']['H05-03']['complete'])
        self.assertFalse(result['terminal'])
        self.assertFalse(result['terminal_evidence']['H05-03']['contact_information_complete'])
        ok, ev = ob._placement('box', 'table')
        self.assertFalse(ok)
        self.assertFalse(ev['released'])

    def test_every_contact_hidden_keeps_empty_information(self):
        env, ob = self.fixture(lambda p: False)
        with patch('g1_scoring_observer.mujoco.mj_contactForce') as force:
            result = sample(ob, .05)
        force.assert_not_called()
        self.assertEqual(ob._quality_contacts, [])
        self.assertFalse(result['terminal'])

    def test_full_visibility_matches_unfiltered_contacts(self):
        env, ob = self.fixture(lambda p: True)
        baseline = SceneScoringObserver(env).start()
        self.assertEqual(ob._contacts(), baseline._contacts())
        self.assertEqual(ob._quality_contacts, baseline._quality_contacts)


if __name__ == '__main__':
    unittest.main(verbosity=2)
