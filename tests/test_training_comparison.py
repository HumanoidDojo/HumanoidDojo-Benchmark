"""Verify comparison semantics without loading a GPU model."""
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('dojo_training_comparison', ROOT / 'portable/conda_training/tests/compare_training.py')
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


class ComparisonContracts(unittest.TestCase):
    def tensor_file(self, path, metadata):
        header = {'weight': {'dtype': 'F32', 'shape': [2], 'data_offsets': [0, 8]}, '__metadata__': metadata}
        raw = json.dumps(header).encode()
        path.write_bytes(struct.pack('<Q', len(raw)) + raw + struct.pack('<ff', 1.25, -3.5))

    def test_tensor_payload_comparison_ignores_serialized_path_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b = root / 'before', root / 'after'
            a.mkdir(); b.mkdir()
            self.tensor_file(a / 'model.safetensors', {'run': '/before/path'})
            self.tensor_file(b / 'model.safetensors', {'run': '/after/longer/path'})
            self.assertNotEqual((a / 'model.safetensors').read_bytes(), (b / 'model.safetensors').read_bytes())
            result = comparison.compare_safetensors(a, b)
            self.assertEqual(len(result), 1)
            self.assertTrue(result[0]['exact_equal'])
            self.assertEqual(result[0]['max_abs_difference'], 0)
            self.assertEqual(result[0]['before']['elements'], 2)

    def test_final_huggingface_root_does_not_double_count_intermediate_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b = root / 'before', root / 'after'
            for folder in [a, b]:
                (folder / 'checkpoint-2').mkdir(parents=True)
                self.tensor_file(folder / 'model.safetensors', {})
                self.tensor_file(folder / 'checkpoint-2/model.safetensors', {})
            self.assertEqual(len(comparison.compare_safetensors(a, b, recursive=False)), 1)

    def test_truncated_or_empty_payload_cannot_claim_nonempty_parameters(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'bad.safetensors'
            header = json.dumps({'weight': {'dtype': 'F32', 'shape': [2], 'data_offsets': [0, 0]}}).encode()
            path.write_bytes(struct.pack('<Q', len(header)) + header)
            with self.assertRaisesRegex(ValueError, 'payload'):
                comparison.safetensor_payloads(path)

    def test_bfloat16_payload_finite_check_handles_inf_nan_and_maximum(self):
        self.assertTrue(comparison.finite_block(struct.pack('<HH', 0x3f80, 0x7f7f), 'BF16'))
        for bits in [0x7f80, 0xff80, 0x7fc1]:
            self.assertFalse(comparison.finite_block(struct.pack('<H', bits), 'BF16'))

    def test_equal_infinity_and_nan_are_never_accepted_as_finite(self):
        import numpy as np
        for value in [np.nan, np.inf, -np.inf]:
            result = comparison.compare_array(np.array([value]), np.array([value]))
            self.assertFalse(result['finite_values'])
            self.assertTrue(result['finite_checked'])
            self.assertIsNone(result['max_abs_difference'])
        empty = comparison.compare_array(np.array([]), np.array([]))
        self.assertTrue(empty['empty_tensor'])

    def test_acceptance_requires_data_loss_finite_nonempty_and_two_updates(self):
        import copy
        run = {'effective_config': {'resources': {}, 'seed': 42},
               'environment': {'python': '3.11.18', 'torch_cuda': '12.6', 'modules': {'torch': {'version': '2.7.0'}}},
               'worker_bindings': {'files': [{'source': 'worker.py', 'source_sha256': 'same'}]},
               'launch_gpus': [1], 'data_binding': {'episodes': 50, 'fps': 50},
               'training': {'completed_optimizer_steps': 2}, 'exit': {'returncode': 0, 'training_process_completed': True}}
        report = {'runs': {'before': copy.deepcopy(run), 'after': copy.deepcopy(run)}, 'same_resolved_data': True,
                  'independence_conditions': {'different_output_directories': True, 'different_checkpoint_paths': True,
                      'checkpoints_within_own_outputs': True, 'different_source_checkouts': True},
                  'loss_records_present': True, 'loss_records_exact_equal': True,
                  'parameter_comparison': {'tensor_count': 1, 'parameter_elements': 2,
                    'all_named_parameters_exact_equal': True, 'all_parameter_values_finite_checked': True}}
        comparison.evaluate_acceptance(report)
        self.assertTrue(report['comparison_passed'])
        for category, key, value in [('top', 'same_resolved_data', False), ('top', 'loss_records_present', False),
              ('top', 'loss_records_exact_equal', False), ('params', 'parameter_elements', 0),
              ('params', 'all_parameter_values_finite_checked', False), ('params', 'all_named_parameters_exact_equal', False)]:
            changed = copy.deepcopy(report)
            target = changed if category == 'top' else changed['parameter_comparison']
            target[key] = value
            comparison.evaluate_acceptance(changed)
            self.assertFalse(changed['comparison_passed'])
        for category, key, value in [('gpu', 'launch_gpus', [0]), ('data', 'episodes', 49), ('data', 'fps', 30),
                                     ('identity', 'different_checkpoint_paths', False)]:
            changed = copy.deepcopy(report)
            target = (changed['runs']['after'] if category == 'gpu' else
                      changed['runs']['after']['data_binding'] if category == 'data' else changed['independence_conditions'])
            target[key] = value
            comparison.evaluate_acceptance(changed)
            self.assertFalse(changed['comparison_passed'])

    def test_actual_run_and_checkpoint_paths_must_be_independent(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / 'first', Path(tmp) / 'second'
            for path in [a, b]:
                (path / 'checkpoint').mkdir(parents=True)
                (path / 'training.json').write_text(json.dumps({'checkpoint': str(path / 'checkpoint')}))
            self.assertTrue(all(comparison.independent_run_artifacts(a, b).values()))
            self.assertFalse(comparison.independent_run_artifacts(a, a)['different_output_directories'])
            (b / 'training.json').write_text(json.dumps({'checkpoint': str(a / 'checkpoint')}))
            result = comparison.independent_run_artifacts(a, b)
            self.assertFalse(result['different_checkpoint_paths'])
            self.assertFalse(result['checkpoints_within_own_outputs'])

    def test_same_source_checkout_cannot_masquerade_as_migration_comparison(self):
        path = Path('/same-checkout')
        with self.assertRaisesRegex(ValueError, 'separate before/after source'):
            comparison.run(SimpleNamespace(model='XR1', before=path, after=path))

    def test_fastwam_partial_or_wrong_step_checkpoint_is_rejected(self):
        import numpy as np
        complete = {'step': 2, 'mot': {'weight': np.ones(2)}, 'proprio_encoder': {'weight': np.ones(1)}}
        self.assertEqual(set(comparison.select_fastwam_parameters(complete)), {'mot', 'proprio_encoder'})
        for broken in [{'step': 2, 'proprio_encoder': complete['proprio_encoder']},
                       dict(complete, step=1), dict(complete, mot={})]:
            with self.assertRaises(ValueError):
                comparison.select_fastwam_parameters(broken)

    def test_repeat_comparison_rejects_baseline_as_repeat_without_execute(self):
        import sys
        with mock.patch.dict(sys.modules, {'compare_training': comparison}):
            spec = importlib.util.spec_from_file_location('dojo_original_repeat', ROOT / 'portable/conda_training/tests/repeat_original_training.py')
            repeat = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(repeat)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            report = path / 'comparison.json'
            report.write_text(json.dumps({'model': 'GR00T', 'runs': {'before': {'output': str(path)}}}))
            with self.assertRaisesRegex(ValueError, 'self comparison'):
                repeat.run(SimpleNamespace(comparison=report, output=path, execute=False))

    def test_tqdm_latest_loss_is_selected_without_inventing_precision(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'train.log'
            path.write_text('Training: 1/2 [00:01, loss=18.6]\nTraining: 2/2 [00:02, loss=18.6]\n' +
                            'Training: 2/2 [00:03, loss=15.1]\nTraining: 2/2 [00:04, loss=15.1]\n')
            rows = comparison.losses(path)
            self.assertEqual([row['values']['loss'] for row in rows], [18.6, 15.1])
            self.assertTrue(all(row['precision'] == 'native_formatted_display_not_full_scalar' for row in rows))

    def test_harness_waits_for_existing_gpu_thresholds_without_weakening_them(self):
        samples = ['0, 1, 100\n', '0, 1, 0\n', '0, 1, 0\n']
        with mock.patch.object(comparison.subprocess, 'check_output', side_effect=samples) as query, \
             mock.patch.object(comparison.time, 'sleep') as pause:
            comparison.wait_for_gpus('0')
        self.assertEqual(query.call_count, 3)
        self.assertEqual(pause.call_count, 2)

    def test_native_json_and_huggingface_literal_losses_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'train.log'
            path.write_text('model loaded\n{"step": 2, "loss": 1.25, "time": "different"}\n' +
                            "{'train_loss': 0.75, 'epoch': 0.2, 'train_runtime': 15}\n")
            self.assertEqual(comparison.losses(path), [{'step': 2, 'values': {'loss': 1.25}, 'precision': 'native_scalar_log'},
                                                      {'step': 0.2, 'values': {'train_loss': 0.75}, 'precision': 'native_scalar_log'}])

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'Requires CPU torch')
    def test_xiaomi_native_full_module_export_is_compared_without_hiding_bfloat16_changes(self):
        import torch
        spec = importlib.util.spec_from_file_location('dojo_native_pair', ROOT / 'portable/conda_training/tests/collect_native_training_pair.py')
        collector = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(collector)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prefix = root / 'conda'
            folders = [root / 'before', root / 'after']
            for index, folder in enumerate(folders):
                native = folder / 'native'
                checkpoint = native / 'final_model'
                checkpoint.mkdir(parents=True)
                values = {
                    'launch-plan.json': dict(native_output=str(native), model='XiaomiXR1', suite='dex', variant='fivefinger',
                        specification={'view': str(root / 'view'), 'state': 72, 'action': 104},
                        conda_prefix=str(prefix), reference_original=index == 0, source_manifest_sha256='frozen'),
                    'command.json': dict(gpus=list(range(8)), steps=2, scheduler_steps=40000),
                    'exit.json': {'returncode': 0},
                    'preflight.json': dict(samples=['same-sample'], foreign_venv_modules={},
                        modules={name: str(prefix / name / '__init__.py') for name in ('torch', 'numpy', 'transformers')}),
                    'native/result.json': dict(passed=True, step=2),
                    'native/optimizer_coverage.json': dict(passed=True),
                }
                for name, value in values.items():
                    (folder / name).write_text(json.dumps(value))
                (folder / 'training.log').write_text('{"step": 2, "loss": 1.25}\n')
                state = {'weight': torch.tensor([1., 2.], dtype=torch.bfloat16),
                         'bias': torch.tensor([0.], dtype=torch.bfloat16)}
                if index:
                    state['weight'][0] += 1 / 128
                torch.save({'module': state}, checkpoint / 'model_states.pt')
            report = collector.collect(*folders)
            result = report['parameter_comparison']
            self.assertTrue(report['all_contracts_passed'])
            self.assertEqual(result['tensor_count'], 2)
            self.assertEqual(result['parameter_elements'], 3)
            self.assertEqual(result['different_tensor_count'], 1)
            self.assertEqual(result['max_abs_difference'], 1 / 128)
            self.assertTrue(result['all_parameter_values_finite_checked'])
            self.assertFalse(report['strict_numerical_equality'])
            self.assertFalse(report['before_after_equivalence_accepted'])


if __name__ == '__main__':
    unittest.main()
