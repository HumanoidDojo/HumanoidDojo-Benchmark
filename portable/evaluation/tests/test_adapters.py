"""Native-format and cross-model routing contracts, without loading ML weights."""
import argparse
import copy
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE/'adapters')]
from core import read, validate_model, action_indices
from evaluate import model_config, docker_command, snapshot_checkpoint
from checkpoint_layout import validate_checkpoint
from groot import make_observation, pack_actions, STATE_GROUPS
from pi05 import Pi05Policy


class AdapterTests(unittest.TestCase):
    def test_custom_config_is_not_looked_up_in_builtin_registry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = read(HERE/'examples/new_model.json')
            spec['name'] = 'MyNewResearchModel'
            (root/'adapter').mkdir()
            spec['adapter_dir'] = 'adapter'
            path = root/'model.json'; path.write_text(json.dumps(spec))
            args = argparse.Namespace(model_config=path, model='XR1', resource=[], policy_image=None)
            actual = model_config(args)
            self.assertEqual(actual['name'], 'MyNewResearchModel')
            self.assertEqual(actual['adapter_dir'], str(root/'adapter'))
            self.assertNotIn(actual['name'], read(HERE/'models.json'))

    def test_unknown_builtin_error_points_to_custom_interface(self):
        args = argparse.Namespace(model_config=None, model='MyNewResearchModel', resource=[], policy_image=None)
        with self.assertRaisesRegex(ValueError, '--model-config'):
            model_config(args)

    def test_custom_checkpoint_format_is_owned_by_adapter_not_display_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root/'my_weights.bin').write_bytes(b'checkpoint format contract fixture')
            for name in ('MyNewResearchModel', 'XR1', 'pi05'):
                # Even a display-name collision does not select a built-in format.
                rows, digest = snapshot_checkpoint(root, {'name': name})
                self.assertEqual([r['path'] for r in rows], ['my_weights.bin'])
                self.assertEqual(len(digest), 64)

    def test_builtin_checkpoint_validation_survives_display_rename(self):
        spec = copy.deepcopy(read(HERE/'models.json')['pi05'])
        spec['name'] = 'MyFineTunedPi05'
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, 'params/_METADATA'):
                snapshot_checkpoint(Path(tmp), spec)

    def test_builtin_xr1_layout_still_checked_explicitly(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, 'data_features.json'):
                snapshot_checkpoint(Path(tmp), read(HERE/'models.json')['XR1'])

    def test_builtin_models_and_real_importable_factories(self):
        models = read(HERE/'models.json')
        self.assertEqual(set(models), {'XR1', 'Psi0', 'GR00T', 'pi05', 'XiaomiXR1', 'FastWAM'})
        for spec in models.values():
            validate_model(spec)
            module, factory = spec['factory'].split(':')
            self.assertTrue(callable(getattr(importlib.import_module(module), factory)))

    def test_cli_aliases_resolve_to_native_adapters(self):
        for alias, canonical in [('Pi0.5', 'pi05'), ('pi05', 'pi05'), ('psi0', 'Psi0'),
                                 ('groot', 'GR00T'), ('xr-1', 'XR1'), ('xiaomixr1', 'XiaomiXR1'),
                                 ('fastwam', 'FastWAM'), ('FAST-WAM', 'FastWAM')]:
            args = argparse.Namespace(model_config=None, model=alias, resource=[], policy_image=None)
            self.assertEqual(model_config(args)['name'], canonical)

    def test_state_order_is_model_specific_with_no_lost_joints(self):
        models = read(HERE/'models.json')
        reference = set(models['XR1']['state_joint_names'])
        for spec in models.values():
            self.assertEqual(set(spec['state_joint_names']), reference)
        self.assertEqual(models['pi05']['state_joint_names'][22], 'left_hand_index_0_joint')
        self.assertEqual(models['pi05']['state_joint_names'][29], 'right_shoulder_pitch_joint')
        self.assertEqual(models['Psi0']['state_joint_names'][29], 'left_hand_thumb_0_joint')
        self.assertEqual(models['GR00T']['state_joint_names'][29], 'left_hand_index_0_joint')

    def test_rates_cover_reference_replanning_interval(self):
        models = read(HERE/'models.json')
        for name in ('Psi0', 'XiaomiXR1'):
            self.assertEqual(models[name]['action_rate_hz'], 30)
            self.assertEqual(action_indices(30, 30), [0, 0, 1, 1, 2, 3, 3, 4, 4, 5])
        self.assertEqual(action_indices(50, 16), list(range(10)))

    def test_resources_must_be_explicit_local_and_duplicate_free(self):
        args = argparse.Namespace(model_config=None, model='Psi0', policy_image=None)
        with tempfile.TemporaryDirectory() as tmp:
            args.resource = ['qwen='+tmp, 'clip='+tmp]
            self.assertEqual(set(model_config(args)['resources']), {'qwen', 'clip'})
            for values in (['qwen=relative'], ['qwen='+tmp, 'qwen='+tmp], ['../bad='+tmp]):
                args.resource = values
                with self.assertRaises(ValueError):
                    model_config(args)

    def test_model_inputs_are_mounted_readonly_inside_isolated_runtime(self):
        spec = copy.deepcopy(read(HERE/'models.json')['Psi0'])
        spec['resources'] = {'qwen': '/weights/qwen', 'clip': '/weights/clip'}
        command = docker_command('test', 'sha256:abc', {'reference_runtime': '/reference', 'gpu': 0},
                                 Path('/run'), 'policy', spec, Path('/checkpoint'))
        self.assertIn('type=bind,src=/weights/qwen,dst=/resources/qwen,readonly', command)
        self.assertIn('type=bind,src=/weights/clip,dst=/resources/clip,readonly', command)
        self.assertEqual(command[command.index('--network')+1], 'none')
        self.assertIn('--read-only', command)

    def test_wrong_native_formats_fail_before_gpu_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ('pi05', 'Psi0', 'GR00T', 'XiaomiXR1'):
                with self.assertRaisesRegex(ValueError, 'Missing '+name):
                    validate_checkpoint(Path(tmp), read(HERE/'models.json')[name])

    def test_pi05_rejects_ambiguous_normalization_and_missing_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root/'params').mkdir(); (root/'params/_METADATA').write_text('{}')
            spec = read(HERE/'models.json')['pi05']
            for asset in ('R01_R10', 'O01_O10'):
                target = root/'assets'/asset; target.mkdir(parents=True); (target/'norm_stats.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'exactly one'):
                validate_checkpoint(root, spec)
            spec['parameters']['asset_id'] = 'R01_R10'
            with self.assertRaisesRegex(ValueError, 'OCDBT'):
                validate_checkpoint(root, spec)
            (root/'params/manifest.ocdbt').write_bytes(b'shard manifest')
            validate_checkpoint(root, spec)

    def test_groot_observation_keeps_named_groups_rgb_and_gravity(self):
        state = np.arange(46, dtype=np.float32); rgb = np.zeros((480, 640, 3), np.uint8)
        obs = make_observation(rgb, state, 'scan product')
        self.assertEqual(obs['video']['ego_view'].shape, (1, 1, 480, 640, 3))
        for key, start, end in STATE_GROUPS:
            np.testing.assert_array_equal(obs['state'][key], state[None, None, start:end])
        self.assertEqual(obs['language']['annotation.human.task_description'], [['scan product']])

    def test_groot_actions_are_physical_sonic_then_left_and_right_hands(self):
        result = pack_actions({'motion_token': np.ones((1, 40, 64)),
                    'left_hand_joints': np.full((1, 40, 7), 2), 'right_hand_joints': np.full((1, 40, 7), 3)})
        self.assertEqual(result.shape, (40, 78))
        np.testing.assert_array_equal(result[0], [1]*64+[2]*7+[3]*7)
        with self.assertRaises(ValueError):
            pack_actions({'motion_token': np.zeros((1, 40, 78)), 'left_hand_joints': np.zeros((1, 40, 7)),
                         'right_hand_joints': np.zeros((1, 40, 7))})

    def test_pi05_sampling_uses_case_seed_and_restores_physical_output(self):
        policy = Pi05Policy.__new__(Pi05Policy); policy.horizon = 16
        policy.policy = Mock(); policy.reset({'instruction': 'test task'})
        policy.policy.infer.return_value = {'motion_token': np.ones((16, 64)),
                            'left_hand_joints': np.full((16, 7), 2), 'right_hand_joints': np.full((16, 7), 3)}
        observation = dict(rgb=np.zeros((480, 640, 3), np.uint8), state=np.arange(43, dtype=np.float32), seed=123)
        first = policy.predict(observation); policy.predict(observation)
        calls = policy.policy.infer.call_args_list
        np.testing.assert_array_equal(calls[0].kwargs['noise'], calls[1].kwargs['noise'])
        self.assertEqual(calls[0].kwargs['noise'].shape, (16, 80))
        self.assertEqual(calls[0].args[0]['prompt'], 'test task')
        np.testing.assert_array_equal(calls[0].args[0]['state'], observation['state'])
        self.assertEqual(first.dtype, np.float32)
        np.testing.assert_array_equal(first[0], [1]*64+[2]*7+[3]*7)


if __name__ == '__main__':
    unittest.main()
