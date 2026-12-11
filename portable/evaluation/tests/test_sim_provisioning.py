"""Verify the distribution boundary: unavailable native builds cannot fall back."""
import hashlib
import contextlib
import io
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location('sim_setup', ROOT/'tools/setup_evaluation.py')
setup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(setup)


def sha(value):
    return hashlib.sha256(value).hexdigest()


class SimulationProvisioningTests(unittest.TestCase):
    def test_owned_failed_installation_resumes_without_recreating_conda(self):
        with tempfile.TemporaryDirectory() as tmp:
            project=Path(tmp);prefix=project/'envs/eval-isaac';calls=[];fail=True
            def command(argv, **kwargs):
                nonlocal fail
                calls.append(argv)
                if 'create' in argv:
                    (prefix/'bin').mkdir(parents=True)
                    (prefix/'bin/python').write_text('owned installer fixture')
                elif 'install' in argv and fail:
                    fail=False
                    raise subprocess.CalledProcessError(1,argv)
                return subprocess.CompletedProcess(argv,0)
            args=['isaac','--project',str(project),'--conda','fixture-conda']
            with patch.object(setup.shutil,'which',return_value='/fixture-conda'), patch.object(setup.subprocess,'run',side_effect=command), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(subprocess.CalledProcessError):setup.main(args)
                owner=json.loads((prefix/setup.OWNER).read_text())
                self.assertEqual(owner['status'],'failed')
                self.assertEqual(owner['attempts'],1)
                before=(prefix/setup.OWNER).read_bytes();n=len(calls)
                self.assertEqual(setup.main(args+['--resume','--dry-run']),0)
                self.assertEqual(before,(prefix/setup.OWNER).read_bytes())
                self.assertEqual(n,len(calls))
                self.assertEqual(setup.main(args+['--resume','--offline']),0)
            self.assertEqual(sum('create' in c for c in calls),1)
            owner=json.loads((prefix/setup.OWNER).read_text())
            self.assertEqual(owner['status'],'complete')
            self.assertEqual(owner['attempts'],2)
            self.assertTrue((prefix/'dojo-evaluation-install.json').is_file())

    def test_resume_rejects_unowned_and_different_profile_without_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            project=Path(tmp);prefix=project/'envs/eval-isaac'
            (prefix/'bin').mkdir(parents=True);(prefix/'bin/python').write_text('unowned fixture')
            args=['isaac','--project',str(project),'--resume','--dry-run']
            with patch.object(setup.subprocess,'run') as run:
                with self.assertRaisesRegex(ValueError,'not owned'):setup.main(args)
                owner=setup.owner_identity(prefix,'sim');owner['status']='failed'
                (prefix/setup.OWNER).write_text(json.dumps(owner))
                before=(prefix/setup.OWNER).read_bytes()
                with self.assertRaisesRegex(ValueError,'differ'):setup.main(args)
                self.assertEqual(before,(prefix/setup.OWNER).read_bytes())
                run.assert_not_called()

    def test_shared_resume_does_not_silently_become_model_training_resume(self):
        with self.assertRaisesRegex(ValueError,'shared sim/isaac'):
            setup.main(['XR1','--resume','--dry-run'])

    def test_partial_training_environment_is_not_reported_as_reusable(self):
        with tempfile.TemporaryDirectory() as tmp:
            project=Path(tmp);prefix=project/'envs/xr1'
            (prefix/'bin').mkdir(parents=True);(prefix/'bin/python').write_text('fixture')
            marker=prefix/'.dojo-setup.json'
            marker.write_text(json.dumps({'model':'XR1','status':'created'}))
            before=marker.read_bytes()
            with patch.object(setup.subprocess,'run') as run, contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError,'tools/setup_training.py XR1'):
                    setup.main(['XR1','--project',str(project)])
                self.assertEqual(before,marker.read_bytes())
                marker.write_text(json.dumps({'model':'XR1','status':'installed_pending_training_validation'}))
                self.assertEqual(setup.main(['XR1','--project',str(project)]),0)
                marker.unlink()  # Existing manual/legacy prefixes retain read-only reuse.
                self.assertEqual(setup.main(['XR1','--project',str(project)]),0)
                run.assert_not_called()

    def test_native_plan_pins_supported_abi_and_never_uses_public_index(self):
        prefix, commands = setup.installation_plan('sim', Path('/tmp/example-project'))
        self.assertIn('python=3.11.18', commands[0])
        self.assertIn('--no-index', commands[1])
        self.assertIn('--require-hashes', commands[1])
        self.assertNotIn('--extra-index-url', commands[1])
        self.assertIn('verify_runtime.py', commands[-1][3])

    def test_missing_original_artifact_fails_cli_before_conda_or_prefix_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)/'project'
            result = subprocess.run([sys.executable, '-I', '-B', str(ROOT/'tools/setup_evaluation.py'),
                                     'sim', '--project', str(project), '--conda', 'not-a-conda',
                                     '--sim-runtime', str(Path(tmp)/'absent')],
                                    text=True, capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn('fab30a4', result.stderr)
            self.assertFalse(project.exists())

    def test_exact_bundle_materializes_but_modified_payload_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); sim = root/'spec'; sim.mkdir()
            manifest = b'{"project_derived_distribution":true}\n'
            requirements = b'example==1 --hash=sha256:abc\n'
            wheel = b'unchanged installed native library fixture'
            archive = root/'runtime.zip'
            with zipfile.ZipFile(archive, 'w') as z:
                z.writestr('runtime-v1/manifest.json', manifest)
                z.writestr('runtime-v1/requirements.txt', requirements)
                z.writestr('runtime-v1/wheelhouse/example.whl', wheel)
            lock = {'manifest_sha256':sha(manifest), 'requirements_sha256':sha(requirements),
                    'packages':[{'filename':'example.whl', 'bytes':len(wheel), 'sha256':sha(wheel)}],
                    'artifact':{'directory':'runtime-v1','filename':'runtime.zip',
                                'bytes':archive.stat().st_size,'sha256':sha(archive.read_bytes())}}
            (sim/'runtime-lock.json').write_text(json.dumps(lock))
            with patch.object(setup, 'SIM', sim):
                output = setup.materialize_sim_runtime(root/'project', archive)
                self.assertEqual((output/'wheelhouse/example.whl').read_bytes(), wheel)
                self.assertEqual(setup.verify_sim_runtime(output), output)
                (output/'wheelhouse/example.whl').write_bytes(b'modified')
                with self.assertRaisesRegex(ValueError, 'differs'):
                    setup.materialize_sim_runtime(root/'project', archive)
                archive.write_bytes(b'changed archive')
                with self.assertRaisesRegex(ValueError, 'pinned release artifact'):
                    setup.materialize_sim_runtime(root/'different-project', archive)
                self.assertFalse((root/'different-project').exists())


if __name__ == '__main__':
    unittest.main()
