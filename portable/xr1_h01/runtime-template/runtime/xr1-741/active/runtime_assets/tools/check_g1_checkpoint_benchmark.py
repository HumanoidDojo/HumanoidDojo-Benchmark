"""Transfer integrity and generic reporting checks; synthetic data only."""
import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from g1_checkpoint_benchmark import build_eval_command, file_sha256, report, verify_files


class CheckpointBenchmarkTests(unittest.TestCase):
    def test_corrupted_same_size_weights_and_wrong_step_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'model.safetensors').write_bytes(b'weights')
            (root/'trainer_state.json').write_text('{"global_step":40000}')
            manifest = dict(global_step=40000, files=[dict(path=n, bytes=(root/n).stat().st_size,
                            sha256=file_sha256(root/n)) for n in ('model.safetensors','trainer_state.json')])
            verify_files(root, manifest)
            (root/'model.safetensors').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                verify_files(root, manifest)
            (root/'model.safetensors').write_bytes(b'weights')
            manifest['global_step'] = 80000
            with self.assertRaisesRegex(ValueError, 'global_step'):
                verify_files(root, manifest)

    def test_manifest_cannot_escape_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            outer = Path(folder)
            root = outer/'checkpoint'
            root.mkdir()
            (outer/'outside').write_text('outside')
            manifest = dict(files=[dict(path='../outside',bytes=7,sha256=file_sha256(outer/'outside'))])
            with self.assertRaisesRegex(ValueError, 'escapes'):
                verify_files(root, manifest)

    def test_another_task_and_paths_with_spaces_are_passed_as_arguments(self):
        args = argparse.Namespace(policy_config=Path('/tmp/config with spaces.json'),scene='office',task='O04',
            episodes=3,seed=42,quality_reference=Path('/tmp/demo with spaces'),max_sim_seconds=90.,
            appearance_profile='original',spatial_randomization=False)
        cmd = build_eval_command(args,dict(runtime=dict(humanoidbench_root='/tmp/another sim')),Path('/tmp/run'))
        self.assertEqual(cmd[cmd.index('--task')+1],'O04')
        self.assertEqual(cmd[cmd.index('--quality-reference')+1],'/tmp/demo with spaces')
        self.assertIn('--no-spatial-randomization',cmd)
        self.assertNotIn('H02',cmd)

    def test_incomplete_run_preserves_null_score_and_invalid_attempt(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = dict(summary=dict(attempts=2,successes=0,run_complete=False,
                mean_official_score_all_valid=None,benchmark_40_task_score=None),results=[
                dict(task_id='H02',status='ERROR',error='<invalid transport>',scoring=dict(official_score=None)),
                dict(task_id='H02',status='FAIL',scoring=dict(official_score=0,
                    fatal_events=[dict(code='fall',message='lost balance')]))])
            (root/'results.json').write_text(json.dumps(source))
            before = file_sha256(root/'results.json')
            with redirect_stdout(io.StringIO()):
                result=report(root)
            self.assertIsNone(result['summary']['mean_official_score_all_valid'])
            self.assertIsNone(result['summary']['benchmark_40_task_score'])
            self.assertFalse(result['summary']['run_complete'])
            self.assertEqual(result['fatal_event_counts'],{'fall':1})
            self.assertIn('&lt;invalid transport&gt;', (root/'benchmark_report.html').read_text())
            self.assertEqual(before,file_sha256(root/'results.json'))


if __name__=='__main__':
    unittest.main(verbosity=2)
