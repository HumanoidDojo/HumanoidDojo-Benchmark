"""Check truthful capability reporting and refusal before launching missing backends."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BOOT = 'import sys;sys.path.insert(0,sys.argv.pop(1));from humanoiddojo.cli import main;raise SystemExit(main())'


def cli(*args, repo=None):
    return subprocess.run([sys.executable, '-I', '-B', '-c', BOOT, str(ROOT / 'src'),
                           '--repo', str(repo or ROOT), *args], capture_output=True, text=True)


class MethodsCLI(unittest.TestCase):
    def test_doctor_does_not_claim_runtime_ready(self):
        r = cli('doctor')
        self.assertEqual(r.returncode, 0, r.stderr)
        state = json.loads(r.stdout)
        self.assertTrue(state['training_runtime_available'])
        self.assertFalse(state['scoring_runtime_available'])
        self.assertTrue(state['psi0_cpu_conversion_available'])
        self.assertIn('train', state['enabled_commands'])
        self.assertIn('score', state['disabled_commands'])

    def test_blocked_workflows_do_not_create_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'must-not-exist'
            for command in ('eval', 'score', 'score-suite',
                            'scene-verify', 'scene-prepare', 'scene-dependencies', 'accept-cpu'):
                r = cli(command, '--model', 'psi0', '--output', str(output))
                self.assertEqual(r.returncode, 2, (command, r.stderr))
                state = json.loads(r.stderr)
                self.assertFalse(state['backend_launched'])
                self.assertFalse(state['host_fallback_used'])
                self.assertTrue(state['missing'])
                self.assertFalse(output.exists())

    def test_tasks_keep_all_40_and_129_phases(self):
        r = cli('tasks')
        self.assertEqual(r.returncode, 0, r.stderr)
        tasks = json.loads(r.stdout)['tasks']
        self.assertEqual(len({r['task_id'] for r in tasks}), 40)
        self.assertEqual(sum(len(r['phases']) for r in tasks), 129)

    def test_models_preserve_verified_and_skipped_scopes(self):
        r = cli('models')
        self.assertEqual(r.returncode, 0, r.stderr)
        models = json.loads(r.stdout)['models']
        self.assertEqual(len(models), 8)
        self.assertEqual({r['model'] for r in models if r['current_subset_runtime']=='passed'}, {'Psi0','XR1','pi05','FastWAM','XiaomiXR1','GR00T'})
        self.assertEqual({r['model'] for r in models if r['current_subset_runtime']=='skipped_by_owner'}, {'StarVLA','OpenWAM'})

    def test_missing_or_relative_checkout_is_rejected(self):
        self.assertEqual(cli('doctor', repo='.').returncode, 2)
        with tempfile.TemporaryDirectory() as temporary:
            self.assertEqual(cli('doctor', repo=temporary).returncode, 2)

    def test_downloader_remains_explicit(self):
        r = cli('data', '--help')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('--token-file', r.stdout)
        r = cli('data', 'verify', '--output', 'relative-path')
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('--output must be absolute', r.stderr)


if __name__ == '__main__':
    unittest.main()
