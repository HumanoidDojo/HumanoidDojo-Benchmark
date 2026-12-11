import importlib.util
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('behavior_comparison', ROOT / 'tools/compare_behavior.py')
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


class ComparisonTests(unittest.TestCase):
    def fixture(self, root, action=1., status='failed', state_hash='initial-state'):
        root.mkdir()
        manifest = {key: hashlib.sha256(key.encode()).hexdigest() if key.endswith('_sha256') else key
                    for key in comparison.IDENTITY_FIELDS}
        manifest.update(schema='humanoiddojo-behavior-evidence-v1',
                        initial_state_sha256=hashlib.sha256(state_hash.encode()).hexdigest(),
                        numerical={'actions': 'actions.npz'}, scoring={'result': 'score.json'})
        (root / 'evidence.json').write_text(json.dumps(manifest))
        np.savez(root / 'actions.npz', actions=np.full((2, 78), action, dtype=np.float32))
        (root / 'score.json').write_text(json.dumps({'status': status, 'official_score': 10., 'phases': [True, False]}))

    def test_same_inputs_and_outputs_match_and_changed_actions_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / 'before', Path(tmp) / 'after'
            self.fixture(a)
            self.fixture(b)
            self.assertTrue(comparison.compare(a, b)['passed'])
            np.savez(b / 'actions.npz', actions=np.full((2, 78), 2., dtype=np.float32))
            self.assertFalse(comparison.compare(a, b)['passed'])

    def test_scoring_change_and_nonfinite_output_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / 'before', Path(tmp) / 'after'
            self.fixture(a)
            self.fixture(b, status='success')
            self.assertFalse(comparison.compare(a, b)['passed'])
            np.savez(b / 'actions.npz', actions=np.full((2, 78), np.nan, dtype=np.float32))
            self.assertFalse(comparison.compare(a, b)['passed'])

    def test_different_initial_states_and_unsafe_artifacts_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / 'before', Path(tmp) / 'after'
            self.fixture(a)
            self.fixture(b, state_hash='different')
            with self.assertRaisesRegex(ValueError, 'same identities'):
                comparison.compare(a, b)
            with self.assertRaises(ValueError):
                comparison.safe_file(a, '../secret')

    def test_empty_arrays_empty_scores_and_nonfinite_json_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / 'before', Path(tmp) / 'after'
            self.fixture(a)
            self.fixture(b)
            for path in (a, b):
                np.savez(path / 'actions.npz', actions=np.empty((0, 78), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, 'nonempty'):
                comparison.compare(a, b)
            for path in (a, b):
                np.savez(path / 'actions.npz', actions=np.ones((1, 78), dtype=np.float32))
                (path / 'score.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'status'):
                comparison.compare(a, b)
            for path in (a, b):
                (path / 'score.json').write_text('{"status":"success","official_score":Infinity}')
            with self.assertRaisesRegex(ValueError, 'Nonfinite'):
                comparison.compare(a, b)

    def test_original_gripper_result_and_native_envelope_compare_without_rewriting(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / 'before', Path(tmp) / 'after'
            self.fixture(a)
            self.fixture(b)
            result = {'status': 'failed', 'replay_score': 0., 'terminal_outcome': 'REVIEW',
                      'phases': [{'id': 'R05-01', 'complete': False}]}
            (a / 'score.json').write_text(json.dumps(result))
            (b / 'score.json').write_text(json.dumps({'suite': 'tac', 'result': result}))
            self.assertTrue(comparison.compare(a, b)['passed'])
            result['terminal_outcome'] = 'FAILURE'
            (b / 'score.json').write_text(json.dumps({'result': result}))
            self.assertFalse(comparison.compare(a, b)['passed'])

    def test_same_directory_and_alias_cannot_be_a_paired_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, alias = Path(tmp) / 'before', Path(tmp) / 'alias'
            self.fixture(a)
            alias.symlink_to(a, target_is_directory=True)
            for other in (a, alias):
                with self.assertRaisesRegex(ValueError, 'separate directories'):
                    comparison.compare(a, other)

    def test_main_equal_public_scores_do_not_hide_raw_evidence_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / 'before', Path(tmp) / 'after'
            self.fixture(a)
            self.fixture(b)
            public = {'status': 'success', 'official_score': 100.}
            envelope = dict(task_id='H01', numbering_version='public-v1', snapshot=public,
                            runtime_evidence=dict(task_id='H01', numbering_version='runtime-v1',
                                snapshot=dict(public, rubric_sha256='a' * 64,
                                              terminal_evidence={'status': 'REVIEW'})))
            for p in (a, b):
                (p / 'score.json').write_text(json.dumps(envelope))
            self.assertTrue(comparison.compare(a, b)['passed'])
            for field, replacement in (('rubric_sha256', 'b' * 64),
                                       ('terminal_evidence', {'status': 'SUCCESS'})):
                changed = json.loads(json.dumps(envelope))
                changed['runtime_evidence']['snapshot'][field] = replacement
                (b / 'score.json').write_text(json.dumps(changed))
                self.assertFalse(comparison.compare(a, b)['passed'])
            changed = json.loads(json.dumps(envelope))
            changed['runtime_evidence']['numbering_version'] = 'different-runtime'
            (b / 'score.json').write_text(json.dumps(changed))
            self.assertFalse(comparison.compare(a, b)['passed'])


if __name__ == '__main__':
    unittest.main()
