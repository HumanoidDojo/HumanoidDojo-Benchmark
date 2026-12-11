"""Packaging contracts with explicit synthetic files; no trained-weight claims."""
import copy
import importlib.util
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE/'adapters')]
from core import read, write, sha
from export_checkpoint import export_training, xiaomi_weights
from execution import environment
from evaluate import training_checkpoint
from fastwam_adapter import validate_timebase, upsample_actions


class CheckpointExportTests(unittest.TestCase):
    def fixture(self, root, name, artifact='native'):
        checkpoint = root/artifact; checkpoint.mkdir(parents=True)
        (root/'dataset/meta').mkdir(parents=True)
        write(root/'training.json', dict(status='completed', optimizer_updates=2))
        write(root/'checkpoint-manifest.json', dict(schema='humanoiddojo-native-training-checkpoint-v1',
            model=name, suite='Main', physical_action_dim=78, checkpoint=str(checkpoint),
            dataset=str(root/'dataset'), resources={}, training_report='training.json',
            action_horizon=32 if name == 'FastWAM' else read(HERE/'models.json')[name]['action_horizon'],
            fps=50 if name == 'XiaomiXR1' else read(HERE/'models.json')[name]['action_rate_hz']))
        return checkpoint, copy.deepcopy(read(HERE/'models.json')[name])

    def test_xr1_uses_saved_run_statistics_when_native_checkpoint_metadata_lacks_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'training'
            checkpoint, model = self.fixture(root, 'XR1', 'run/checkpoint-2')
            write(checkpoint/'data_features.json', {'dataset_path': '/training/input'})
            write(checkpoint.parent/'data_features.json', {'normalization': {
                k: {'mean': [0.]*width, 'std': [1.]*width} for k, width in [('state',46),('action',78)]}})
            write(checkpoint/'pretrained_model/config.json', {'fixture': True})
            weights = checkpoint/'pretrained_model/model.safetensors'; weights.write_bytes(b'synthetic packaging fixture')
            receipt = export_training(root, root.parent/'export', model)
            self.assertEqual(sha(root.parent/'export/checkpoint/pretrained_model/model.safetensors'), sha(weights))
            self.assertEqual(sha(root.parent/'export/checkpoint/data_features.json'), sha(checkpoint.parent/'data_features.json'))
            self.assertFalse(receipt['statistics_recomputed'])
            self.assertFalse(receipt['evaluation_reload_validated'])

    def test_missing_saved_normalization_is_rejected_instead_of_recomputed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'training'
            checkpoint, model = self.fixture(root, 'XR1')
            write(checkpoint/'pretrained_model/config.json', {})
            (checkpoint/'pretrained_model/model.safetensors').write_bytes(b'fixture')
            with self.assertRaisesRegex(ValueError, 'no statistics are synthesized'):
                export_training(root, root.parent/'export', model)

    def test_psi0_binds_exact_saved_run_config_and_prepared_training_statistics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'training'
            checkpoint, model = self.fixture(root, 'Psi0', 'run/checkpoints/ckpt_2')
            (checkpoint/'model.safetensors').write_bytes(b'fixture')
            write(root/'run/run_config.json', {'model': {'fixture': True}})
            write(root/'dataset/meta/stats_psi0.json', {'fixture': 'saved training statistics'})
            write(root/'foundation/config.json', {'model_type': 'qwen3_vl'})
            (root/'clip').mkdir()
            receipt = export_training(root, root.parent/'export', model,
                                      {'weights': str(root/'foundation'), 'clip': str(root/'clip')})
            exported = read(root.parent/'export/model.json')
            self.assertEqual(exported['resources']['qwen'], str(root/'foundation'))
            self.assertEqual(sha(root.parent/'export/checkpoint/dataset_statistics.json'), sha(root/'dataset/meta/stats_psi0.json'))
            self.assertEqual(sha(root.parent/'export/checkpoint/run_config.json'), sha(root/'run/run_config.json'))
            self.assertFalse(receipt['statistics_recomputed'])

    def test_fastwam_stride_one_training_and_original_stride_five_are_separate_contracts(self):
        from omegaconf import OmegaConf
        for stride in (1, 5):
            with self.subTest(stride=stride), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)/'training'
                checkpoint, model = self.fixture(root, 'FastWAM', 'checkpoints')
                weights = checkpoint/'weights/step_000002.pt'; weights.parent.mkdir(); weights.write_bytes(b'fixture')
                OmegaConf.save(OmegaConf.create({'data': {'train': {'num_frames': 33, 'global_sample_stride': stride}}}), root/'config.yaml')
                write(root/'dataset_stats.json', {'state': {'default': {}}, 'action': {
                    name: {} for name in ('motion_token','left_hand_joints','right_hand_joints')}})
                (root/'foundation').mkdir(); (root/'foundation/Wan2.2_VAE.pth').write_bytes(b'fixture')
                (root/'text-cache').mkdir()
                write(root/'worker-bindings.json', {'bindings': {'text-cache': str(root/'text-cache')}})
                export_training(root, root.parent/'export', model, {'foundation': str(root/'foundation')})
                spec = read(root.parent/'export/model.json')
                self.assertEqual(spec['action_horizon'], 32*stride)
                self.assertEqual(validate_timebase(spec, 32, stride), stride)
                actions = np.arange(32*78,dtype=np.float32).reshape(32,78)
                if stride == 1:
                    np.testing.assert_array_equal(upsample_actions(actions, stride), actions)
                else:
                    np.testing.assert_array_equal(upsample_actions(actions, stride), upsample_actions(actions))
                with self.assertRaises(ValueError):
                    validate_timebase(spec, 32, 5 if stride == 1 else 1)
                self.assertEqual(sha(root.parent/'export/checkpoint/model.pt'), sha(weights))
                # Exercise the isolated CLI; importing adapters in this test
                # must not accidentally provide a hidden common.py dependency.
                cli_model = copy.deepcopy(model)
                cli_model['resources'] = {'foundation': str(root/'foundation')}
                write(root/'cli-model.json', cli_model)
                result = subprocess.run([sys.executable, '-I', '-B', str(HERE/'export_checkpoint.py'),
                    '--training-output', str(root), '--model-config', str(root/'cli-model.json'),
                    '--output', str(root.parent/'cli-export')], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_pi05_uses_recorded_native_horizon_and_training_tokenizer_filename(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'training'
            checkpoint, model = self.fixture(root, 'pi05')
            manifest = read(root/'checkpoint-manifest.json'); manifest['action_horizon'] = 32
            write(root/'checkpoint-manifest.json', manifest)
            write(root/'pi05-native-config.json', {'model': {'action_horizon': 32}})
            write(checkpoint/'params/_METADATA', {})
            (checkpoint/'params/manifest.ocdbt').write_bytes(b'synthetic packaging fixture')
            write(checkpoint/'assets/train/norm_stats.json', {'fixture': True})
            (root/'tokenizer').mkdir(); (root/'tokenizer/paligemma_tokenizer.model').write_bytes(b'fixture')
            export_training(root, root.parent/'export', model, {'tokenizer': str(root/'tokenizer')})
            actual = read(root.parent/'export/model.json')
            self.assertEqual(actual['action_horizon'], 32)
            self.assertEqual(actual['environment']['DOJO_TOKENIZER'], str(root/'tokenizer/paligemma_tokenizer.model'))
            manifest['action_horizon'] = 30
            write(root/'checkpoint-manifest.json', manifest)
            with self.assertRaisesRegex(ValueError, 'action_horizon differ'):
                export_training(root, root.parent/'bad-export', model)

    def test_explicit_cuda_compat_is_carried_from_saved_training_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'training'
            checkpoint, model = self.fixture(root, 'XR1')
            compat = root/'compat'; compat.mkdir(); (compat/'libcuda.so.1').write_bytes(b'fixture, not a real GPU library')
            write(root/'train-config.json', {'cuda_compat_lib': str(compat)})
            model['resources'] = {}
            training_checkpoint(root, model)
            actual = environment(model, python=sys.executable)
            self.assertTrue(actual['LD_LIBRARY_PATH'].startswith(str(compat)+':'))
            self.assertIn(str(Path(sys.executable).parent.parent/'lib'), actual['LD_LIBRARY_PATH'])

    def test_cli_rejects_export_inside_source_tree_before_creating_any_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'training'
            checkpoint, model = self.fixture(root, 'XR1')
            write(checkpoint/'pretrained_model/config.json', {})
            (checkpoint/'pretrained_model/model.safetensors').write_bytes(b'fixture')
            write(root/'model.json', model)
            before = {str(p.relative_to(root)): sha(p) for p in root.rglob('*') if p.is_file()}
            result = subprocess.run([sys.executable, '-I', '-B', str(HERE/'export_checkpoint.py'),
                '--training-output', str(root), '--model-config', str(root/'model.json'),
                '--output', str(checkpoint/'pretrained_model/export')], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('must be disjoint', result.stderr)
            after = {str(p.relative_to(root)): sha(p) for p in root.rglob('*') if p.is_file()}
            self.assertEqual(before, after)
            self.assertFalse((checkpoint/'pretrained_model/export').exists())

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'Run in a model environment with PyTorch for serialization acceptance')
    def test_xiaomi_zero2_full_native_tensors_keep_names_dtypes_and_values(self):
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/'final-step-000002.ckpt/checkpoint/mp_rank_00_model_states.pt'
            source.parent.mkdir(parents=True)
            weights = {'_forward_module.model.weight': torch.arange(6, dtype=torch.bfloat16).reshape(2,3),
                       '_forward_module.model.bias': torch.tensor([.25, -.5], dtype=torch.float32)}
            torch.save({'module': weights, 'param_shapes': [{k:v.shape for k,v in weights.items()}]}, source)
            receipt = xiaomi_weights(source.parent.parent, root/'export.pt')
            actual = torch.load(root/'export.pt', weights_only=True)['module']
            self.assertTrue(receipt['native_deepspeed_model_states'])
            self.assertTrue(receipt['lightning_wrapper_removed'])
            for name, value in weights.items():
                target = actual[name.removeprefix('_forward_module.')]
                self.assertEqual(target.dtype, value.dtype)
                self.assertTrue(torch.equal(target, value))
            training = root/'training'
            checkpoint, model = self.fixture(training, 'XiaomiXR1', 'checkpoints')
            native = checkpoint/'final-step-000002.ckpt/checkpoint/mp_rank_00_model_states.pt'
            native.parent.mkdir(parents=True)
            torch.save({'module': weights, 'param_shapes': [{k:v.shape for k,v in weights.items()}]}, native)
            write(training/'normalization.json', {'mean': [0.], 'std': [1.], 'q01': [0.], 'q99': [1.]})
            write(training/'effective-config.json', {'model': {'params': {'model': {'fixture': True}}}})
            (root/'qwen').mkdir()
            export_training(training, root/'training-export', model, {'qwen': str(root/'qwen')})
            spec = read(root/'training-export/model.json')
            self.assertEqual(spec['action_rate_hz'], 50)
            self.assertEqual(read(HERE/'models.json')['XiaomiXR1']['action_rate_hz'], 30)
            torch.save({'module': weights, 'param_shapes': [{'_forward_module.model.missing': (2,3)}]}, source)
            with self.assertRaisesRegex(ValueError, 'Partitioned or missing'):
                xiaomi_weights(source.parent.parent, root/'bad-export.pt')


if __name__ == '__main__':
    unittest.main()
