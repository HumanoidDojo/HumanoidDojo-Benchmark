"""Training entry regressions; generated episodes are not GPU acceptance evidence."""
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))
import test_conda_training as conda_tests
launcher = conda_tests.launcher
load = conda_tests.load


class TrainingEntry(unittest.TestCase):
    def preview(self, project, *extra):
        output = io.StringIO()
        with mock.patch.object(sys, 'argv', ['train', 'XR1', '--project', str(project), '--dry-run', *extra]), contextlib.redirect_stdout(output):
            launcher.main()
        return json.loads(output.getvalue())

    def test_default_config_matches_original_h10_recipe_and_long_run_is_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            original = conda_tests.CondaTraining().fixture(project, 'XR1')
            report = self.preview(project)
            self.assertEqual(report['config'], dict(original, world_size=8, global_batch=8))
            self.assertEqual(report['task'], 'H10')
            self.assertEqual(report['episodes'], 50)
            self.assertFalse(report['new_split'])
            self.assertFalse(report['resampling'])
            long = self.preview(project, '--steps', '40000')
            self.assertEqual(long['config']['steps'], 40000)
            self.assertFalse((project / 'runs').exists())

    def test_other_main_task_and_external_data_keep_task_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            conda_tests.CondaTraining().fixture(project, 'XR1')
            source = project / 'data/dataset/Humanoid-Main%20/Apartment/H10/50hz'
            external = project / 'local-episodes'
            source.rename(external)
            info = json.loads((external / 'meta/info.json').read_text())
            info['total_episodes'] = 7
            (external / 'meta/info.json').write_text(json.dumps(info))
            registry = json.loads((ROOT / 'benchmark/public/tasks.json').read_text())
            prompt = next(row['runtime_prompt'] for row in registry['tasks'] if row['task_id'] == 'O03')
            tasks_file = external / 'meta/tasks.jsonl'
            tasks_file.write_text(json.dumps({'task_index': 37, 'task': prompt}) + '\n')
            before = tasks_file.read_bytes()
            report = self.preview(project, '--task', 'O03', '--data', str(external), '--steps', '51')
            self.assertEqual(report['task'], 'O03')
            self.assertEqual(report['episodes'], 7)
            self.assertEqual(report['data'], str(external))
            self.assertEqual(tasks_file.read_bytes(), before)
            with mock.patch.object(sys, 'argv', ['train', 'XR1', '--project', tmp, '--task', 'H10', '--data', str(external), '--dry-run']), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    launcher.main()

    def test_unimplemented_suite_and_resume_fail_before_model_or_resources(self):
        with tempfile.TemporaryDirectory() as tmp:
            for args in [['--suite', 'Dex'], ['--suite', 'Tac'], ['--suite', 'Real'], ['--resume', '/missing/checkpoint']]:
                with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        self.preview(Path(tmp), *args)

    def test_bound_workers_stay_unchanged_and_compile_with_explicit_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            bindings = {'output': str(output), 'data': str(output / 'data with spaces'), 'weights': str(output / 'weights')}
            result = launcher.materialize_workers(output, bindings)
            receipt = json.loads((output / 'worker-bindings.json').read_text())
            for row in receipt['files']:
                source = ROOT / row['source']
                self.assertEqual(row['source_sha256'], hashlib.sha256(source.read_bytes()).hexdigest())
                bound = result / source.name
                compile(bound.read_text(), str(bound), 'exec')
            for name in ['xr1', 'psi0', 'pi05', 'fastwam', 'groot', 'xiaomi']:
                constants = [node.value for node in ast.walk(ast.parse((result / (name + '.py')).read_text())) if isinstance(node, ast.Constant)]
                self.assertNotIn('/data', constants)
                self.assertNotIn('/weights', constants)

    def test_checkpoint_manifest_retains_native_artifact_without_claiming_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / 'native-checkpoint'
            checkpoint.mkdir()
            (root / 'training.json').write_text(json.dumps({'checkpoint': str(checkpoint)}))
            launcher.write_checkpoint_manifest(root, {'model': 'XR1', 'task': 'O03', 'data': '/existing/data', 'episodes': 7,
                                                      'fps': 50, 'config': {'action_horizon': 30}, 'resources': {'weights': '/existing/weights'}})
            report = json.loads((root / 'checkpoint-manifest.json').read_text())
            self.assertEqual(report['checkpoint'], str(checkpoint))
            self.assertFalse(report['evaluation_reload_validated'])
            self.assertFalse(report['resume_supported_by_launcher'])


class PreparationTaskBinding(unittest.TestCase):
    def test_psi0_converter_receives_selected_task_and_existing_data(self):
        prepare = load('dojo_prepare_tasks', 'portable/conda_training/prepare.py')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'existing30hz'
            (data / 'meta').mkdir(parents=True)
            (data / 'meta/info.json').write_text(json.dumps({'total_episodes': 3}))
            out = root / 'run'
            out.mkdir()
            converter = mock.Mock()
            args = ['prepare', '--repo', str(ROOT), '--model', 'Psi0', '--task', 'O03',
                    '--data', str(data), '--output', str(out), '--resources', '{}']
            with mock.patch.object(prepare, 'load', return_value=converter), mock.patch.object(sys, 'argv', args):
                prepare.main()
            call = converter.convert.call_args.args
            self.assertEqual(call[:3], (data, out / 'data-input', 'O03'))
            selection = json.loads((out / 'data-selection.json').read_text())
            self.assertEqual(selection['task'], 'O03')
            self.assertEqual(selection['episodes'], 3)
            self.assertEqual(selection['fps'], 30)


class ManifestSelection(unittest.TestCase):
    def test_office_explicit_existing_path_is_verified_against_correct_subset(self):
        verify = load('dojo_verify_data', 'portable/conda_training/verify_data.py')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = root / 'repo/datasets/v1.0'
            meta.mkdir(parents=True)
            data = root / 'existing-dataset'
            (data / 'meta').mkdir(parents=True)
            (data / 'meta/info.json').write_text(json.dumps({'fps': 50, 'total_episodes': 7, 'total_frames': 28}))
            payload = b'unchanged recorded episode'
            (data / 'episode').write_bytes(payload)
            paths = ['meta/info.json', 'episode']
            inventory = {'snapshot_id': 'fixture', 'files': {'Humanoid-Main /Office/O03/50hz/' + p: {
                'bytes': (data / p).stat().st_size, 'sha256': verify.sha256(data / p)} for p in paths}}
            (meta / 'files.json').write_text(json.dumps(inventory))
            (meta / 'manifest.json').write_text(json.dumps({'snapshot_id': 'fixture', 'files_manifest_sha256': verify.sha256(meta / 'files.json')}))
            argv = ['verify', '--repo', str(root / 'repo'), '--dataset', str(root / 'unused'), '--data', str(data), '--tasks', 'O03', '--hz', '50hz']
            with mock.patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()):
                verify.main()
            (data / 'episode').write_bytes(b'corrupt')
            with mock.patch.object(sys, 'argv', argv), self.assertRaisesRegex(ValueError, 'mismatched'):
                verify.main()


HAS_CPU_DATA = all(importlib.util.find_spec(name) is not None for name in ['numpy', 'pyarrow'])


@unittest.skipUnless(HAS_CPU_DATA, 'CPU data regression requires numpy and pyarrow')
class RecordedViewRegression(unittest.TestCase):
    def fixture(self, root, episodes):
        import numpy as np
        import pyarrow as pa
        import pyarrow.parquet as pq
        source = root / 'source'
        (source / 'meta').mkdir(parents=True)
        (source / 'data/chunk-000').mkdir(parents=True)
        (source / 'videos').mkdir()
        (source / 'videos/recording.mp4').write_bytes(b'video bytes are not rewritten by this converter')
        contract = json.loads((ROOT / 'portable/psi0/contract.json').read_text())
        names = contract['state_names'] + contract['ignored_state_names']
        info = {'codebase_version': 'v2.1', 'fps': 50, 'total_episodes': episodes, 'total_frames': episodes * 2,
                'features': {'observation.state': {'dtype': 'float32', 'shape': [46], 'names': names},
                             'action': {'dtype': 'float32', 'shape': [78], 'names': contract['action_names']},
                             'task_index': {'dtype': 'int64', 'shape': [1], 'names': None}}}
        groups = [('left_leg', 6), ('right_leg', 6), ('waist', 3), ('left_arm', 7),
                  ('right_arm', 7), ('left_hand', 7), ('right_hand', 7), ('projected_gravity', 3)]
        state = {}
        start = 0
        for group, width in groups:
            state[group] = {'start': start, 'end': start + width, 'original_key': 'observation.state'}
            start += width
        modality = {'state': state, 'action': {'motion_token': {'start': 0, 'end': 64, 'original_key': 'action'},
                    'left_hand_joints': {'start': 64, 'end': 71, 'original_key': 'action'},
                    'right_hand_joints': {'start': 71, 'end': 78, 'original_key': 'action'}}}
        (source / 'meta/info.json').write_text(json.dumps(info))
        (source / 'meta/modality.json').write_text(json.dumps(modality))
        (source / 'meta/tasks.jsonl').write_text(json.dumps({'task_index': 37, 'task': 'Existing instruction'}) + '\n')
        for index in range(episodes):
            table = pa.table({'observation.state': (np.arange(92, dtype=np.float32).reshape(2, 46) + index).tolist(),
                              'action': (np.arange(156, dtype=np.float32).reshape(2, 78) + index).tolist(), 'task_index': [37, 37]})
            pq.write_table(table, source / f'data/chunk-000/episode_{index:06d}.parquet')
        return source

    def test_original_h10_50_episode_conversion_is_byte_identical(self):
        current = load('dojo_data_view', 'portable/native/scripts/data_view.py')
        baseline = load('dojo_data_view_baseline', 'tests/fixtures/native_data_view_v1.py')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self.fixture(root, 50)
            before = {p.relative_to(source).as_posix(): p.read_bytes() for p in source.rglob('*') if p.is_file()}
            outputs = []
            for name, module in [('baseline', baseline), ('current', current)]:
                parent = root / name
                parent.mkdir()
                module.create(source, parent / 'view')
                outputs.append({p.relative_to(parent).as_posix(): p.read_bytes() for p in parent.rglob('*') if p.is_file()})
            self.assertEqual(outputs[0], outputs[1])
            self.assertEqual(before, {p.relative_to(source).as_posix(): p.read_bytes() for p in source.rglob('*') if p.is_file()})

    def test_non_50_episode_conversion_preserves_rows_actions_and_task_index(self):
        import numpy as np
        import pyarrow.parquet as pq
        current = load('dojo_data_view_small', 'portable/native/scripts/data_view.py')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self.fixture(root, 3)
            view = current.create(source, root / 'view')
            info = json.loads((view / 'meta/info.json').read_text())
            self.assertEqual(info['total_episodes'], 3)
            self.assertEqual(info['total_frames'], 6)
            self.assertEqual((source / 'meta/tasks.jsonl').read_bytes(), (view / 'meta/tasks.jsonl').read_bytes())
            for file in sorted((view / 'data').rglob('*.parquet')):
                original = pq.read_table(source / file.relative_to(view))
                converted = pq.read_table(file)
                self.assertEqual(original['task_index'].to_pylist(), converted['task_index'].to_pylist())
                self.assertEqual(original['action'].to_pylist(), converted['action'].to_pylist())
                np.testing.assert_array_equal(np.asarray(converted['action.motion_token'].to_pylist()), np.asarray(original['action'].to_pylist())[:, :64])
                self.assertEqual(len(converted), len(original))


if __name__ == '__main__':
    unittest.main()
