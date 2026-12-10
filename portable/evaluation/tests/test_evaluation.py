"""Contract tests require NumPy; no GPU, ML model or scene is used here."""
import copy
import importlib
import json
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import numpy as np
from core import read, write, validate_model, validate_selection, validate_deadline, aggregate, grouped_summary, model_fingerprint
from policy_api import PolicyClient, receive, MAX_BYTES, validate_actions
from policy_worker import serve
from evaluate import snapshot_checkpoint, load_result, select_cases


class ConfigurationTests(unittest.TestCase):
    def test_random_start_selects_and_retains_one_actual_trial_per_task(self):
        # Zero is a private manifest slot; it is never a saved start selection.
        self.assertEqual(select_cases(['H01', 'H02']), [('H01', 0), ('H02', 0)])

    def test_random_episodes_repeat_tasks_without_fixed_start_choices(self):
        self.assertEqual(select_cases(['H01', 'H02'], episodes=2),
                         [('H01', 0), ('H01', 0), ('H02', 0), ('H02', 0)])
        for count in (0, -1, 1.5):
            with self.assertRaises(ValueError):
                select_cases(['H01'], episodes=count)

    def test_fresh_random_episodes_are_not_collapsed_in_summary(self):
        base = dict(model='X', checkpoint_sha256='weights', public_task='H01', trial=0,
                    status='FAILURE', initial_state_selection='fresh_spatial_randomization')
        rows = [dict(base, random_seed=10, run='1'), dict(base, random_seed=20, run='2')]
        report = grouped_summary(rows)
        self.assertEqual(report['groups'][0]['valid_attempts'], 2)

    def test_fixed_start_cli_options_are_no_longer_available(self):
        for flag in ('--trial', '--trials', '--random-trial'):
            command = [sys.executable, '-I', '-B', str(HERE/'evaluate.py'),
                       'run', '--task', 'H01', '--preflight-only', flag]
            if flag != '--random-trial':
                command.append('1')
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn('unrecognized arguments', result.stderr)

    def test_task_mapping_is_explicit_not_guessed_from_folder_name(self):
        mapping = {'H04': 'H07', 'H09': 'H10', 'H10': 'H09'}
        self.assertEqual(validate_selection('H04', 19, mapping), 'H07')
        for task, trial in [('H11', 0), ('H04', 20), ('H04', -1)]:
            with self.assertRaises(ValueError):
                validate_selection(task, trial, mapping)

    def test_model_contract_rejects_wrong_actions_and_insufficient_horizon(self):
        base = read(HERE/'models.json')['XR1']
        validate_model(base)
        for changes in ({'action_space': 'joint_angles'}, {'action_rate_hz': 0},
                        {'action_horizon': 1}, {'state_dim': 78}, {'factory': '../bad:run'},
                        {'state_joint_names': [[]]*43}):
            with self.assertRaises(ValueError):
                validate_model({**base, **changes})

    def test_native_30hz_resampling_matches_reference_control_actions(self):
        batch = HERE.parents[1]/'portable/xr1_h01/runtime-template/runtime/xr1-741/active/offline_eval_20261202/native_batch'
        sys.path.insert(0, str(batch))
        from action_tools import control_actions
        from core import action_indices
        actions = np.repeat(np.arange(30)[:, None], 78, axis=1)
        for rate in (30, 50):
            actual = control_actions(actions, rate, 30)[:10, 0].tolist()
            self.assertEqual(actual, action_indices(rate, 30))
        self.assertEqual(control_actions(actions, 30, 30).shape, (50, 78))

    def test_deadline_must_be_finite_and_align_to_physics_control(self):
        self.assertEqual(validate_deadline(180), 9000)
        for value in (0, -1, 180.01, float('nan'), float('inf'), .011):
            with self.assertRaises(ValueError):
                validate_deadline(value)

    def test_failure_denominator_and_grouped_comparison(self):
        rows = [{'status': s} for s in ('SUCCESS', 'FAILURE', 'ERROR', 'INVALID')]
        report = aggregate(rows, 5)
        self.assertEqual(report['valid_attempts'], 2)
        self.assertEqual(report['success_rate_valid'], .5)
        self.assertEqual(report['success_rate_all_requested'], .2)
        def run(name, checkpoint, status, stamp):
            return dict(model=name, checkpoint_sha256=checkpoint, status=status, run=stamp,
                        public_task='H02', trial=0, max_seconds=180, rules_sha256='rules')
        result = grouped_summary([run('XR1', 'a', 'FAILURE', '1'), run('XR1', 'a', 'SUCCESS', '2'),
                                  run('XR1', 'b', 'ERROR', '3'), run('Other', 'c', 'SUCCESS', '4'),
                                  {'status': 'PREFLIGHT_PASSED'}])
        self.assertEqual(len(result['groups']), 3)
        self.assertEqual(result['preflights_excluded'], 1)
        a = next(r for r in result['groups'] if r['checkpoint_sha256'] == 'a')
        self.assertEqual(a['requested'], 1)
        self.assertEqual(a['successes'], 1)

    def test_checkpoint_empty_and_symlink_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaises(ValueError):
                snapshot_checkpoint(root, {'name': 'Other'})
            (root/'weights').write_bytes(b'test fixture, not a real checkpoint')
            rows, fingerprint = snapshot_checkpoint(root, {'name': 'Other'})
            self.assertEqual(len(rows), 1)
            self.assertEqual(len(fingerprint), 64)
            (root/'link').symlink_to(root/'weights')
            with self.assertRaises(ValueError):
                snapshot_checkpoint(root, {'name': 'Other'})

    def test_comparison_identity_includes_actual_image_and_adapter_source(self):
        model = read(HERE/'models.json')['XR1']
        base = model_fingerprint(model, 'sha256:a', {'adapter.py': 'code1'})
        self.assertNotEqual(base, model_fingerprint(model, 'sha256:b', {'adapter.py': 'code1'}))
        self.assertNotEqual(base, model_fingerprint(model, 'sha256:a', {'adapter.py': 'code2'}))

    def test_result_metadata_roundtrip_and_summarize(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write(root/'result.json', dict(status='FAILURE', model='X', public_task='H02', trial=0, run='1'))
            write(root/'provenance.json', dict(checkpoint_sha256='weights', policy_image='image',
                                              model_configuration={'name': 'X'}, rules_sha256='rules'))
            write(root/'request.json', dict(max_control_steps=9000))
            row = load_result(root/'result.json')
            self.assertEqual(row['max_seconds'], 180)
            self.assertEqual(row['rules_sha256'], 'rules')
            report = grouped_summary([row])
            self.assertEqual(report['groups'][0]['failures'], 1)


class ProtocolTests(unittest.TestCase):
    def test_nonfinite_and_wrong_dimension_outputs_rejected(self):
        for output in (np.zeros((30, 77)), np.full((30, 78), np.nan)):
            with self.assertRaises(ValueError):
                validate_actions(output, 30)

    def test_untrusted_packet_length_rejected_before_reading_body(self):
        a, b = socket.socketpair()
        try:
            a.sendall(struct.pack('<Q', MAX_BYTES+1))
            with self.assertRaises(ValueError):
                receive(b)
        finally:
            a.close()
            b.close()

    def adapter_roundtrip(self, bad=False):
        # Deliberately synthetic adapter tests only the plugin/IPC contract.
        with tempfile.TemporaryDirectory(prefix='dojo-test-') as temp:
            root = Path(temp)
            name = 'synthetic_bad' if bad else 'synthetic_good'
            (root/(name+'.py')).write_text('''import numpy as np
def create_policy(config):
    class Policy:
        def reset(self, episode):
            assert episode['instruction'] == 'contract test'
        def predict(self, observation):
            assert observation['seed'] == 123
            return np.full((30, 78), VALUE, dtype=np.float32)
        def close(self): pass
    return Policy()
'''.replace('VALUE', "float('nan')" if bad else '0.125'))
            sys.path.insert(0, str(root))
            importlib.invalidate_caches()
            model = {**read(HERE/'examples/new_model.json'), 'name': name, 'factory': name+':create_policy',
                     'adapter_dir': str(root)}
            self.assertNotIn(name, read(HERE/'models.json'))
            write(root/'model.json', model)
            errors = []
            def worker():
                try:
                    serve(root/'model.json', str(root/'policy.sock'))
                except Exception as error:
                    errors.append(error)
            thread = threading.Thread(target=worker, daemon=True)
            thread.start()
            deadline = time.monotonic()+5
            while not (root/'policy-ready.json').exists() and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertTrue((root/'policy-ready.json').exists(), errors)
            client = PolicyClient(str(root/'policy.sock'), 'contract test', {'action_horizon': 30}, 5)
            try:
                if bad:
                    with self.assertRaisesRegex(RuntimeError, 'finite physical actions'):
                        client(np.zeros((480, 640, 3), dtype=np.uint8), np.zeros(46), 123)
                else:
                    actions = client(np.zeros((480, 640, 3), dtype=np.uint8), np.zeros(46), 123)
                    np.testing.assert_array_equal(actions, np.full((30, 78), .125, dtype=np.float32))
            finally:
                client.close()
                thread.join(5)
                sys.path.remove(str(root))
            self.assertFalse(thread.is_alive())
            self.assertEqual(len(errors), 1 if bad else 0)
            self.assertEqual(read(root/'policy-complete.json')['calls'], 0 if bad else 1)

    def test_custom_model_plugin_roundtrip(self):
        self.adapter_roundtrip()

    def test_plugin_nonfinite_output_reaches_client_as_error(self):
        self.adapter_roundtrip(bad=True)


if __name__ == '__main__':
    unittest.main()
