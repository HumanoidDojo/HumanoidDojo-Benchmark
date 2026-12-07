"""Remote non-task contacts are not read; task/G1 forces remain complete."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

sys.path.insert(0, '/home/wbc/projects/humanoidbench')
from check_g1_scoring_observer import toy, fingerprint
from g1_scoring_observer import SceneScoringObserver


XML = '''<mujoco><worldbody><geom name="floor" type="plane" size="10 10 .1"/>
 <body name="table" pos="0 0 .2"><geom type="box" size=".4 .4 .05"/></body>
 <body name="box" pos="0 0 .2999"><freejoint/><geom type="box" size=".05 .05 .05" mass=".35"/></body>
 <body name="remote" pos="5 5 .0499"><freejoint/><geom type="box" size=".05 .05 .05" mass=".35"/></body>
 <body name="g1_pelvis" pos="2 2 .8"/>
 <body name="g1_left_ankle_roll_link" pos="2 2 .0499"><freejoint/><geom type="box" size=".05 .05 .05" mass=".35"/></body>
 <body name="g1_right_hand_palm_link" pos="0 -.0999 .2999"><geom type="box" size=".05 .05 .05"/></body>
 </worldbody></mujoco>'''


class ContactScopeTests(unittest.TestCase):
    def test_remote_body_forces_are_not_queried_but_support_and_hand_are(self):
        env = toy(XML, 'H05', ['box', 'table'])
        ob = SceneScoringObserver(env).start()
        before = fingerprint(env)
        calls = []
        original = mujoco.mj_contactForce

        def record(model, data, index, force):
            calls.append(index)
            return original(model, data, index, force)

        with patch('g1_scoring_observer.mujoco.mj_contactForce', record):
            result = ob._contacts()
        self.assertEqual(before, fingerprint(env))
        remote = env.model.body('remote').id
        foot = env.model.body('g1_left_ankle_roll_link').id
        bodies = [set(int(env.model.geom_bodyid[g]) for g in env.data.contact[i].geom) for i in calls]
        self.assertFalse(any(remote in pair for pair in bodies))
        self.assertTrue(any(foot in pair for pair in bodies))
        self.assertIn(env.model.body('table').id, result['box']['support_bodies'])
        self.assertIn('right', result['box']['hands'])
        self.assertGreater(ob._contact_scope['background_contacts_skipped'], 0)
        self.assertTrue(ob._contact_scope['physical_contacts_unchanged'])

    def test_flex_owner_selection_keeps_task_and_robot_only(self):
        ob = SceneScoringObserver.__new__(SceneScoringObserver)
        ob.m = SimpleNamespace(nflex=2)
        ob.geom_groups = np.array([-1, 0, -1])
        ob.robot_geom_mask = np.array([True, False, False])
        ob._contact_flex_relevant = np.array([False, True, False])
        ob.d = SimpleNamespace(contact=SimpleNamespace(
            geom=np.array([[2, -1], [0, -1], [2, -1], [1, 2]]),
            flex=np.array([[-1, 0], [-1, 0], [-1, 1], [-1, -1]]),
            efc_address=np.array([0, 1, 2, 3])))
        np.testing.assert_array_equal(ob._relevant_contact_indices(), [1, 2, 3])
        self.assertEqual(ob._contact_scope['background_contacts_skipped'], 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
