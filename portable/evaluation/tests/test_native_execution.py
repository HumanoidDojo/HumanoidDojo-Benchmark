"""Native subprocess/IPC acceptance with synthetic inputs, never GPU acceptance."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import execution
from configuration import configure
from core import read, write, validate_model
from evaluate import local_config, training_checkpoint
from paths import load_path_relocated_module
from policy_api import PolicyClient


class NativeExecutionTests(unittest.TestCase):
    def test_real_policy_subprocess_matches_direct_adapter_and_receives_local_paths(self):
        with tempfile.TemporaryDirectory(prefix='dojo-ipc-') as tmp:
            root = Path(tmp)
            (root/'checkpoint').mkdir()
            (root/'checkpoint/weights.txt').write_text('0.25')
            (root/'resource.txt').write_text('0.5')
            source = root/'native_contract_plugin.py'
            source.write_text('''from pathlib import Path
import numpy as np
def create_policy(config):
    offset = float((Path(config['checkpoint'])/'weights.txt').read_text())
    offset += float(Path(config['runtime_paths']['resources']['aux']).read_text())
    class Policy:
        def reset(self, episode): self.offset = offset + len(episode['instruction'])/100
        def predict(self, observation):
            row = np.arange(78, dtype=np.float32)/100 + self.offset
            row += observation['state'][0] + observation['rgb'][0,0,0]/255
            row += np.random.default_rng(observation['seed']).random(78).astype(np.float32)
            return np.tile(row, (30,1)).astype(np.float32)
        def close(self): pass
    return Policy()
''')
            paths = dict(checkpoint=str(root/'checkpoint'), adapter_dir=str(root),
                         resources={'aux': str(root/'resource.txt')}, scratch=str(root/'scratch'))
            model = read(HERE/'examples/new_model.json')
            model.pop('image', None)
            model.update(factory='native_contract_plugin:create_policy', adapter_dir=str(root), runtime_paths=paths)
            write(root/'model.json', model)
            command = execution.command(sys.executable, 'policy', '--spec', root/'model.json',
                                        '--socket', root/'policy.sock')
            env = execution.environment(paths=paths)
            env['PATH'] = ''  # Any implicit Docker or activated-shell dependency fails.
            with (root/'worker.log').open('w+') as log:
                worker = subprocess.Popen(command, env=env, start_new_session=True,
                                          stdout=log, stderr=subprocess.STDOUT)
                client = None
                try:
                    deadline = time.monotonic()+10
                    while not (root/'policy-ready.json').exists() and worker.poll() is None and time.monotonic() < deadline:
                        time.sleep(.01)
                    log.seek(0)
                    self.assertTrue((root/'policy-ready.json').exists(), log.read())
                    client = PolicyClient(str(root/'policy.sock'), 'same input', {'action_horizon': 30}, 5)
                    observation = dict(rgb=np.full((480,640,3), 40, dtype=np.uint8),
                                       state=np.linspace(0,1,46,dtype=np.float32), seed=12345)
                    actual = client(**observation)
                    spec = importlib.util.spec_from_file_location('direct_contract', source)
                    direct_module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(direct_module)
                    direct = direct_module.create_policy(dict(checkpoint=paths['checkpoint'], runtime_paths=paths))
                    direct.reset({'instruction': 'same input'})
                    np.testing.assert_array_equal(actual, direct.predict(observation))
                    client.close(); client = None
                    self.assertEqual(worker.wait(timeout=10), 0)
                    self.assertEqual(read(root/'policy-complete.json')['calls'], 1)
                finally:
                    if client is not None:
                        client.close()
                    self.assertTrue(execution.stop_processes([worker], timeout=5))

    def test_process_group_cleanup_reaps_child_on_interrupt(self):
        with tempfile.TemporaryDirectory() as tmp:
            ready = Path(tmp)/'ready'
            script = '''import pathlib,signal,subprocess,sys,time
child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'])
def stop(*args):
    child.wait(timeout=5)
    sys.exit(0)
signal.signal(signal.SIGTERM,stop)
pathlib.Path(sys.argv[1]).write_text(str(child.pid))
time.sleep(60)
'''
            process = subprocess.Popen([sys.executable, '-I', '-B', '-c', script, str(ready)],
                                       start_new_session=True)
            try:
                deadline = time.monotonic()+5
                while not ready.exists() and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertTrue(ready.exists())
                child_pid = int(ready.read_text())
                self.assertTrue(execution.stop_processes([process], timeout=5))
                with self.assertRaises(ProcessLookupError):
                    os.kill(child_pid, 0)
            finally:
                if process.poll() is None:
                    execution.stop_processes([process], timeout=5)

    def fixture(self, root):
        reference, bundle = root/'reference', root/'bundle'
        for path in [reference/'runtime/xr1-741/deployment/config.json',
                     reference/'runtime/xr1-741/active/releases/outcome_compact_v2_20261202/collect_trial.py',
                     reference/'runtime/xr1-741/active/releases/outcome_compact_v2_20261202/figure_renderer_optimized.py',
                     *[bundle/p for p in ('assets-manifest.json', 'task-numbering.json',
                         'resources/scene-files.json', 'scene-archive.json', 'resources/full40.tar.zst')]]:
            path.parent.mkdir(parents=True, exist_ok=True); path.write_text('{}')
        write(bundle/'task-numbering.json', {'public_to_runtime': {'H01': 'H01'}})
        configure(root/'local.json', reference_runtime=reference, scene_bundle=bundle,
                  workspace=root/'output', isaac_python=sys.executable, sim_python=sys.executable)
        return root/'local.json'

    def test_default_conda_cli_dry_run_never_requires_docker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self.fixture(root)
            self.assertEqual(local_config(config)['backend'], 'conda')
            command = [sys.executable, '-I', '-B', str(HERE/'evaluate.py'), 'run',
                       '--config', str(config), '--task', 'H01', '--preflight-only', '--dry-run']
            result = subprocess.run(command, env=dict(os.environ, PATH=''), capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            actual = json.loads(result.stdout)
            self.assertEqual(actual['backend'], 'conda')
            self.assertEqual(actual['sim_image']['python'], sys.executable)
            self.assertIn('packages', actual['sim_image'])

    def test_explicit_conda_override_on_legacy_configuration_honors_interpreters_without_docker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self.fixture(root)
            legacy = read(config); legacy.pop('backend'); legacy.pop('sim_python')
            write(config, legacy)
            self.assertEqual(local_config(config)['backend'], 'docker')
            result = subprocess.run([sys.executable, '-I', '-B', str(HERE/'evaluate.py'), 'run',
                '--config', str(config), '--backend', 'conda', '--sim-python', sys.executable,
                '--isaac-python', sys.executable, '--task', 'H01', '--preflight-only', '--dry-run'],
                env=dict(os.environ, PATH=''), capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            actual = json.loads(result.stdout)
            self.assertEqual(actual['backend'], 'conda')
            self.assertEqual(actual['sim_image']['python'], sys.executable)

    def test_actual_native_preflight_failure_records_error_and_stops_workers_without_docker(self):
        # Deliberately incomplete runtime exercises the real simulator worker
        # process and failure cleanup, without claiming scene/physics acceptance.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self.fixture(root)
            scene = root/'fixture.mjb'; scene.write_bytes(b'not a valid physics model')
            import hashlib
            write(root/'output/assets-manifest.json', dict(protocol='fixture', tasks={
                'H01': dict(model=str(scene), model_sha256=hashlib.sha256(scene.read_bytes()).hexdigest())}))
            service = root/'reference/runtime/xr1-741/active/releases/outcome_compact_v2_20261202'
            write(service/'outcome_rules_v1/terminal_only_rules.json', {})
            write(root/'reference/runtime/xr1-741/deployment/config.json',
                  dict(batch_dir=str(root/'absent-batch'), scoring_dir=str(root/'absent-scoring'),
                       humanoidbench_dir=str(root/'absent-environment'), controller_dir=str(root/'absent-controller')))
            result = subprocess.run([sys.executable, '-I', '-B', str(HERE/'evaluate.py'), 'run',
                '--config', str(config), '--task', 'H01', '--preflight-only'],
                env=dict(os.environ, PATH=''), capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 1, result.stderr)
            receipt = read(root/'output/latest-run.json')
            self.assertEqual(receipt['status'], 'ERROR')
            self.assertTrue(receipt['workers_stopped'])
            self.assertIn('Preflight failed', receipt['error'])
            self.assertTrue((Path(receipt['run'])/'preflight.log').is_file())

    def test_other_suites_fail_before_main_configuration_or_workers(self):
        for suite in ('Dex', 'Tac', 'Real'):
            result = subprocess.run([sys.executable, '-I', '-B', str(HERE/'evaluate.py'), 'run',
                                     '--suite', suite, '--task', 'S01'], capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn('different observation/action/scoring contract', result.stderr)
        model = read(HERE/'models.json')['XR1']
        with self.assertRaisesRegex(ValueError, 'Main only'):
            validate_model(dict(model, suite='Dex'))

    def test_relocation_changes_path_literals_without_changing_computation(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/'builder.py'
            source.write_text("ROOT='/xr/source'\nTEXT='keep /xr/source in documentation'\n"
                              "def calculate(x): return (x * 1.25 + 2) / 3\n")
            relocated = load_path_relocated_module('relocated_builder', source, {'/xr': Path(tmp)/'xr'})
            self.assertEqual(relocated.ROOT, str(Path(tmp)/'xr/source'))
            self.assertEqual(relocated.TEXT, 'keep /xr/source in documentation')
            inputs = np.linspace(-5, 5, 100, dtype=np.float32)
            np.testing.assert_array_equal(relocated.calculate(inputs), (inputs*1.25+2)/3)

    def test_training_output_bridge_preserves_native_checkpoint_and_validation_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root/'native').mkdir(); (root/'qwen').mkdir()
            write(root/'checkpoint-manifest.json', dict(schema='humanoiddojo-native-training-checkpoint-v1',
                  model='Psi0', suite='Main', physical_action_dim=78, checkpoint='native', fps=30, action_horizon=30,
                  resources={'qwen': str(root/'qwen')}, evaluation_reload_validated=False))
            model = dict(checkpoint_format='Psi0', required_resources=['qwen'], resources={})
            actual, receipt = training_checkpoint(root, model)
            self.assertEqual(actual, root/'native')
            self.assertEqual(model['resources']['qwen'], str(root/'qwen'))
            self.assertFalse(receipt['evaluation_reload_validated'])
            with self.assertRaisesRegex(ValueError, 'differs'):
                training_checkpoint(root, dict(model, checkpoint_format='GR00T'))

    def test_setup_plan_reuses_model_training_prefix_and_pins_shared_workers(self):
        spec = importlib.util.spec_from_file_location('setup_evaluation', HERE.parents[1]/'tools/setup_evaluation.py')
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            for model in module.MODELS:
                prefix, commands = module.installation_plan(model, project)
                self.assertEqual(prefix, project/'envs'/model.lower())
                self.assertIn(str(HERE.parents[1]/'tools/setup_training.py'), commands[0])
            for worker, version in module.PYTHONS.items():
                prefix, commands = module.installation_plan(worker, project)
                self.assertIn('python='+version, commands[0])
                self.assertEqual(prefix, project/'envs'/('eval-'+worker))

    def test_saved_xiaomi_fifty_hz_clock_does_not_change_historical_thirty_hz_preset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root/'native').mkdir()
            write(root/'checkpoint-manifest.json', dict(schema='humanoiddojo-native-training-checkpoint-v1',
                  model='XiaomiXR1', suite='Main', physical_action_dim=78, checkpoint='native',
                  fps=50, action_horizon=30, resources={}))
            model = read(HERE/'models.json')['XiaomiXR1']; model['resources'] = {}
            self.assertEqual(model['action_rate_hz'], 30)
            training_checkpoint(root, model)
            self.assertEqual(model['action_rate_hz'], 50)
            self.assertEqual(read(HERE/'models.json')['XiaomiXR1']['action_rate_hz'], 30)


if __name__ == '__main__':
    unittest.main()
