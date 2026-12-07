"""Keep hidden task forces while excluding unrelated hidden contacts."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from check_g1_contact_scope import XML
from check_g1_scoring_observer import toy, fingerprint
from check_g1_tactile_filter import fixture as tactile_fixture
from g1_contact_visibility import ContactVisibility, make_contact_visibility
from g1_humanoidbench_cameras import camera_rigs
from g1_humanoidbench_teleop import parser
from g1_scoring_observer import SceneScoringObserver
from g1_tactile import SimTactile


def fixture(scope='camera_task'):
    cameras = ''.join(f'<body name="{body}" pos="100 100 100"/>'
                      for body, _, _ in camera_rigs().values())
    env = toy(XML.replace('</worldbody>', cameras + '</worldbody>'),
              'H05', ['box', 'table'])
    env.scene = 'reference_apartment'
    env.contact_information_scope = scope
    return env, SceneScoringObserver(env).start()


class TaskContactScopeTests(unittest.TestCase):
    def test_hidden_hand_and_initial_support_survive(self):
        env, observer = fixture()
        before = fingerprint(env)
        baseline = SceneScoringObserver(env)
        env.contact_information_scope = 'all'
        baseline.start()
        calls = []
        native = mujoco.mj_contactForce

        def force(model, data, index, result):
            calls.append(index)
            return native(model, data, index, result)

        with patch('g1_scoring_observer.mujoco.mj_contactForce', force):
            result = observer._contacts()
        self.assertEqual(result, baseline._contacts())
        self.assertTrue(calls)
        self.assertTrue(all(observer._contact_visibility.task_mask(env.data, calls)))
        self.assertFalse(observer._hidden_contact_objects)
        self.assertIn('left', observer._hidden_contact_feet)
        self.assertIn('right', result['box']['hands'])
        table = env.model.body('table').id
        self.assertIn(table, result['box']['support_bodies'])
        self.assertIn(table, observer._initial_supports['box'])
        scope = observer._contact_scope
        self.assertEqual(scope['policy'], 'camera_frusta_or_task')
        self.assertEqual(scope['task_objects'], ['box', 'table'])
        self.assertGreater(scope['outside_camera_task_contacts_retained'], 0)
        self.assertGreater(scope['outside_camera_contacts_skipped'], 0)
        self.assertEqual(scope['visible_relevant_contacts'], 0)
        self.assertEqual(fingerprint(env), before)

    def test_explicit_strict_camera_remains_strict(self):
        env, observer = fixture('camera')
        with patch('g1_scoring_observer.mujoco.mj_contactForce') as force:
            observer._contacts()
        force.assert_not_called()
        self.assertIn('box', observer._hidden_contact_objects)
        self.assertFalse(observer._initial_supports['box'])

    def test_empty_contacts_keep_scope_metadata(self):
        env, observer = fixture()
        env.model.geom_contype[:] = 0
        env.model.geom_conaffinity[:] = 0
        mujoco.mj_forward(env.model, env.data)
        self.assertEqual(env.data.ncon, 0)
        observer._contacts()
        self.assertEqual(observer._contact_scope['policy'], 'camera_frusta_or_task')
        self.assertEqual(observer._contact_scope['observed_relevant_contacts'], 0)

    def test_nested_body_and_flex_sentinels(self):
        cameras = ''.join(f'<body name="{body}" pos="100 100 100"/>'
                          for body, _, _ in camera_rigs().values())
        model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <body name="target"><body name="handle"><geom size=".1"/></body></body>
          <body name="background"><geom size=".1"/></body>
          <flexcomp name="H_doll_floor_volume" type="grid" count="2 2 1"
            spacing=".1 .1 .1" dim="2" mass=".1" pos="10 10 10"/>
        ''' + cameras + '</worldbody></mujoco>')
        visibility = ContactVisibility(model, task_objects=['target', 'H_doll_floor'])
        contacts = SimpleNamespace(contact=SimpleNamespace(
            geom=np.array([[0, 1], [-1, 1], [1, -1], [-1, 1]]),
            flex=np.array([[-1, -1], [0, -1], [-1, 0], [-1, -1]])))
        np.testing.assert_array_equal(visibility.task_mask(contacts, np.arange(4)),
                                      [True, True, True, False])
        self.assertTrue(visibility._task_geoms[model.body('handle').geomadr[0]])
        self.assertFalse(visibility._task_geoms[-1])
        self.assertFalse(visibility._task_flex[-1])

    def test_tactile_keeps_task_flex_forces_when_hidden(self):
        model, data, _, _, _ = tactile_fixture()
        # The genuine hand/flex fixture does not carry camera mounts; isolate
        # projection while still constructing ownership from its real model.
        rigs = {name: ('world', eye, direction)
                for name, (_, eye, direction) in camera_rigs().items()}
        with patch('g1_contact_visibility.camera_rigs', return_value=rigs):
            visibility = ContactVisibility(model, task_objects=['deformable'])
        with patch.object(visibility, 'mask', side_effect=lambda d, points: np.zeros(len(points), dtype=bool)):
            sampler = SimTactile(model, data, contact_visibility=visibility)
            native = mujoco.mj_contactForce
            calls = []

            def force(m, d, index, result):
                calls.append(index)
                return native(m, d, index, result)

            with patch.object(mujoco, 'mj_contactForce', force):
                packet = sampler.sample()
            self.assertTrue(calls)
            self.assertTrue(all(visibility.task_mask(data, calls)))
            # A second hidden, non-task probe also touches the same finger;
            # retaining the flex force must not label the total as complete.
            self.assertEqual(packet['normal_force_N'][5], 0.)
            self.assertEqual(packet['link_valid'][5], 0)
        with patch('g1_contact_visibility.camera_rigs', return_value=rigs):
            complete = ContactVisibility(model, task_objects=['deformable', 'probe'])
        with patch.object(complete, 'mask', side_effect=lambda d, points: np.zeros(len(points), dtype=bool)):
            restored = SimTactile(model, data, contact_visibility=complete).sample()
        baseline = SimTactile(model, data).sample()
        for key in ('normal_force_N', 'force_world_N', 'contact_count',
                    'taxel_normal_force_N', 'taxel_valid'):
            np.testing.assert_array_equal(restored[key], baseline[key])
        self.assertGreater(restored['normal_force_N'][5], 0.)
        self.assertEqual(restored['link_valid'], [1] * 16)

    def test_cli_default_and_full_scope(self):
        self.assertEqual(parser().parse_args([]).contact_information_scope, 'all')
        for scope in ('camera_task', 'camera', 'all'):
            self.assertEqual(parser().parse_args(['--contact-information-scope', scope]).contact_information_scope, scope)
        self.assertIsNone(make_contact_visibility(SimpleNamespace(contact_information_scope='all')))
        with self.assertRaisesRegex(ValueError, 'Unknown contact information scope'):
            make_contact_visibility(SimpleNamespace(contact_information_scope='invalid'))


if __name__ == '__main__':
    unittest.main(verbosity=2)
