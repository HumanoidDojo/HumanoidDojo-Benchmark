"""CPU checks for original specialized restoration; no GPU acceptance is implied."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


special = load('dojo_original_wuji', 'portable/conda_training/specialized/postdit/run.py')


class RestoredSource(unittest.TestCase):
    def test_diagnostics_change_only_the_original_final_mode_dispatch(self):
        diagnostic = load('dojo_wuji_diagnostic', 'portable/conda_training/specialized/postdit/diagnostic_entry.py')
        original = (special.HERE / 'source/formal_entry.py').read_text()
        expected = ast.parse(original)
        for node in ast.walk(expected):
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'sys.argv':
                node.value.elts[-1] = ast.Constant('loader')
        self.assertEqual(ast.dump(diagnostic.diagnostic_tree(original, 'loader')), ast.dump(expected))
        with self.assertRaises(ValueError):
            diagnostic.diagnostic_tree(original, 'train')
        with self.assertRaises(ValueError):
            diagnostic.diagnostic_tree(original.replace("'--mode'", "'--unexpected'"), 'step')

    def test_source_is_bound_to_preexisting_omitted_hashes_and_license_status(self):
        files = special.verified_sources()
        omitted = {row['path']: row for row in json.loads((ROOT / 'release/OMITTED.json').read_text())['files']}
        self.assertEqual(len(files), 29)
        self.assertIn('overlay/data_audit.json', {row['path'] for row in files})
        for row in files:
            self.assertEqual(row['sha256'], omitted[row['archived_path']]['sha256'])
            self.assertEqual(row['original_disposition'], 'hold_third_party_source')
        self.assertIn('pending', (special.HERE / 'NOTICE.md').read_text())

    def test_suite_routes_original_tactile_and_no_tactile_branches_without_relabeling(self):
        self.assertFalse(special.tactile_for_suite('Dex', None))
        self.assertTrue(special.tactile_for_suite('Tac', None))
        self.assertFalse(special.tactile_for_suite('Dex', 'off'))
        self.assertTrue(special.tactile_for_suite('Tac', 'on'))
        for suite, branch in [('Dex', 'on'), ('Tac', 'off'), ('Main', None), ('Real', None)]:
            with self.subTest(suite=suite, branch=branch), self.assertRaises(ValueError):
                special.tactile_for_suite(suite, branch)

    def test_binding_changes_only_explicit_resource_literals(self):
        tree = ast.parse("value='/old/model/weights'; collision='/old/model-extra'; width=104; horizon=64")
        binder = special.BindExplicitPaths({'/old/model': '/new/explicit model'})
        result = ast.fix_missing_locations(binder.visit(tree))
        values = {node.targets[0].id: node.value.value for node in result.body}
        self.assertEqual(values, {'value': '/new/explicit model/weights', 'collision': '/old/model-extra', 'width': 104, 'horizon': 64})
        self.assertEqual(len(binder.changes), 1)

    def test_psi0_overlay_reuses_frozen_source_and_retains_original_tactile_branch(self):
        original = ROOT / 'benchmark/sources/models/Psi0/src/psi/models/psi0.py'
        before = hashlib.sha256(original.read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            runtime = special.materialize(Path(tmp), 'Psi0')
            package = runtime / 'overlay/psi/code/psi'
            self.assertTrue((package / 'utils/__init__.py').is_file())
            self.assertTrue((package / 'config/train/finetune_wuji20_tactile_psi0_config.py').is_file())
            model = (package / 'models/psi0.py').read_text()
            self.assertIn('tactile_fusion', model)
            self.assertEqual(before, hashlib.sha256(original.read_bytes()).hexdigest())
            receipt = json.loads((Path(tmp) / 'source-bindings.json').read_text())
            self.assertFalse(receipt['algorithm_changes'])
            self.assertTrue(receipt['changes'])
            for row in special.verified_sources():
                if row['path'].endswith('.py'):
                    compile((runtime / row['path']).read_text(), row['path'], 'exec')

    def test_action78_is_rejected_instead_of_faking_wuji_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for task in special.TASKS:
                meta = root / task / '50hz/meta'
                meta.mkdir(parents=True)
                (meta / 'info.json').write_text(json.dumps({'codebase_version': 'v2.1', 'fps': 50, 'total_episodes': 50,
                    'total_frames': 1, 'features': {'observation.state': {'shape': [46]}, 'action': {'shape': [78]}}}))
            with self.assertRaisesRegex(ValueError, 'state72/action104'):
                special.data_contract(root, 50, False)


HAS_CPU_DATA = all(importlib.util.find_spec(name) is not None for name in ['numpy', 'pyarrow'])


@unittest.skipUnless(HAS_CPU_DATA, 'Requires CPU numpy and pyarrow')
class OriginalStatistics(unittest.TestCase):
    def test_original_population_statistics_keep_existing_episode_rows(self):
        import numpy as np
        import pyarrow as pa
        import pyarrow.parquet as pq
        stats = load('dojo_wuji_stats', 'portable/conda_training/specialized/postdit/prepare_stats.py')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source'
            (source / 'meta').mkdir(parents=True)
            (source / 'data').mkdir()
            info = {'total_episodes': 1, 'chunks_size': 1000, 'data_path': 'data/episode_{episode_index:06d}.parquet'}
            (source / 'meta/info.json').write_text(json.dumps(info))
            (source / 'meta/episodes.jsonl').write_text(json.dumps({'episode_index': 0, 'length': 3}) + '\n')
            state = np.arange(216, dtype=np.float32).reshape(3, 72)
            action = np.arange(312, dtype=np.float32).reshape(3, 104)
            parquet = source / 'data/episode_000000.parquet'
            pq.write_table(pa.table({'observation.state': state.tolist(), 'action': action.tolist(), 'task_index': [17, 17, 17]}), parquet)
            before = parquet.read_bytes()
            result = stats.statistics([source], root / 'stats.json')
            self.assertEqual(parquet.read_bytes(), before)
            np.testing.assert_allclose(result['observation.state']['mean'], state.astype(np.float64).mean(0))
            np.testing.assert_allclose(result['action']['std'], action.astype(np.float64).std(0))
            np.testing.assert_array_equal(result['action']['q01'], np.quantile(action.astype(np.float64), .01, axis=0))
            np.testing.assert_array_equal(result['action']['q99'], np.quantile(action.astype(np.float64), .99, axis=0))
            self.assertEqual(result['action']['count'], [3])


if __name__ == '__main__':
    unittest.main()
