"""CPU contracts for Conda installation, native dispatch and immutable inputs."""
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


setup = load('dojo_setup', 'tools/setup_training.py')
launcher = load('dojo_launcher', 'portable/conda_training/run.py')


class CondaTraining(unittest.TestCase):
    def test_six_independent_plans_and_extension_build_order(self):
        self.assertEqual(set(setup.PROFILES), set(launcher.MODELS))
        prefixes = set()
        for model, profile in setup.PROFILES.items():
            prefix, commands = setup.installation_plan(model, Path('/project'), 'conda')
            prefixes.add(prefix)
            self.assertIn('python=' + profile['python'], commands[0])
            self.assertIn('cuda-toolkit=' + profile['cuda_toolkit'], commands[0])
            self.assertTrue(all('docker' not in cmd for cmd in commands))
            pins = setup.pinned_requirements(model)
            packages = [arg for cmd in commands[1:] for arg in cmd if '==' in arg]
            self.assertEqual(set(packages), {f'{k}=={v}' for k, v in pins.items()})
            self.assertEqual(len(packages), len(pins))
            torch_step = next(i for i, cmd in enumerate(commands) if any(x.startswith('torch==') for x in cmd))
            for i, cmd in enumerate(commands):
                if any(x.startswith(('deepspeed==', 'flash-attn==')) for x in cmd):
                    self.assertGreater(i, torch_step)
        self.assertEqual(len(prefixes), 6)
        for model in ['XR1', 'pi05']:
            self.assertEqual(setup.pinned_requirements(model)['packaging'], '26.3')
            self.assertEqual(setup.pinned_requirements(model)['setuptools'], '84.2.1')

    def test_offline_plan_has_no_index_and_setup_preview_is_read_only(self):
        _, commands = setup.installation_plan('XR1', Path('/project'), 'conda', Path('/wheels'), True)
        self.assertIn('--offline', commands[0])
        for cmd in commands[1:]:
            self.assertIn('--no-index', cmd)
            self.assertNotIn('--extra-index-url', cmd)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(setup.subprocess, 'run') as run:
            with mock.patch.object(sys, 'argv', ['setup', 'all', '--project', tmp, '--dry-run']), contextlib.redirect_stdout(io.StringIO()):
                setup.main()
            run.assert_not_called()
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_nvidia_stub_frontend_can_resolve_its_build_backend(self):
        _, commands = setup.installation_plan('GR00T', Path('/project'), 'conda')
        vendor = [cmd for cmd in commands if any(arg.startswith('tensorrt-cu12==') for arg in cmd)]
        self.assertEqual(len(vendor), 1)
        self.assertNotIn('--no-build-isolation', vendor[0])
        self.assertIn('https://pypi.nvidia.com', vendor[0])
        _, commands = setup.installation_plan('GR00T', Path('/project'), 'conda', Path('/wheels'), True)
        vendor = next(cmd for cmd in commands if any(arg.startswith('tensorrt-cu12==') for arg in cmd))
        self.assertIn('--no-index', vendor)
        self.assertNotIn('--extra-index-url', vendor)

    def test_general_dependencies_do_not_use_the_gpu_wheel_index(self):
        for model,profile in setup.PROFILES.items():
            _,commands=setup.installation_plan(model,Path('/project'),'conda')
            for command in commands[1:]:
                if any(arg.startswith('torch==') for arg in command):
                    self.assertIn(profile['torch_index'],command)
                else:
                    self.assertNotIn(profile['torch_index'],command)

    def test_conda_cuda_target_headers_and_libraries_are_visible_to_host_compiler(self):
        with tempfile.TemporaryDirectory() as tmp:
            home=Path(tmp)
            include=home/'targets/x86_64-linux/include';include.mkdir(parents=True)
            (include/'cuda_runtime_api.h').write_text('header fixture')
            lib=home/'targets/x86_64-linux/lib';lib.mkdir()
            original={'CPATH':'/existing/include','LIBRARY_PATH':'/existing/lib','CUDA_HOME':str(home)}
            bound=setup.cuda_build_environment(original,home)
            self.assertEqual(bound['CPATH'],str(include)+':/existing/include')
            self.assertEqual(bound['LIBRARY_PATH'],str(lib)+':/existing/lib')
            self.assertEqual(original['CPATH'],'/existing/include')
            self.assertNotIn('CFLAGS',bound)

    def test_existing_unowned_environment_is_not_modified(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / 'envs/xr1'
            prefix.mkdir(parents=True)
            args = mock.Mock(project=Path(tmp), conda='conda', wheelhouse=None,
                             offline=False, clone_from=None, dry_run=False, resume=True)
            with mock.patch.object(setup.shutil, 'which', return_value='/conda'), mock.patch.object(setup.subprocess, 'run') as run:
                with self.assertRaisesRegex(ValueError, 'Environment exists'):
                    setup.install('XR1', args)
                run.assert_not_called()

    def test_hydra_and_quoted_paths_are_bound_without_prefix_collisions(self):
        values = ['/foundation', '/foundation/file', 'model_id=/foundation',
                  'model_id=/foundation/tokenizer', '/foundation-extra', 'x="/foundation"']
        tree = launcher.BindPaths({'foundation': '/project/models/with space'}).visit(ast.parse(repr(values), mode='eval'))
        bound = ast.literal_eval(ast.fix_missing_locations(tree))
        self.assertEqual(bound, ['/project/models/with space', '/project/models/with space/file',
                               'model_id=/project/models/with space', 'model_id=/project/models/with space/tokenizer',
                               '/foundation-extra', 'x="/project/models/with space"'])

    def fixture(self, project, model):
        prefix = project / 'envs' / model.lower()
        (prefix / 'bin').mkdir(parents=True)
        (prefix / 'bin/python').touch()
        (prefix / 'conda-meta').mkdir()
        cfg = json.loads((ROOT / 'configs/conda-h10' / (model + '.json')).read_text())
        data = project / 'data/dataset/Humanoid-Main%20/Apartment/H10' / f"{cfg['fps']}hz/meta"
        data.mkdir(parents=True, exist_ok=True)
        registry = json.loads((ROOT / 'benchmark/public/tasks.json').read_text())
        prompt = next(row['runtime_prompt'] for row in registry['tasks'] if row['task_id'] == 'H10')
        (data / 'info.json').write_text(json.dumps({'fps': cfg['fps'], 'total_episodes': 50,
             'total_frames': 200, 'codebase_version': 'v2.1', 'features': {'action': {'shape': [78]}}}))
        (data / 'tasks.jsonl').write_text(json.dumps({'task_index': 37, 'task': prompt}) + '\n')
        catalogue = project / 'benchmark/public/tasks.json'
        catalogue.parent.mkdir(parents=True, exist_ok=True)
        catalogue.write_text(json.dumps(registry))
        for resource in cfg['resources'].values():
            Path(resource.format(project=project)).mkdir(parents=True, exist_ok=True)
        return cfg

    def test_preview_binds_each_model_to_its_environment_and_selected_gpus(self):
        for model in launcher.MODELS:
            with self.subTest(model=model), tempfile.TemporaryDirectory() as tmp:
                project = Path(tmp)
                self.fixture(project, model)
                capture = io.StringIO()
                with mock.patch.object(sys, 'argv', ['train', model, '--project', tmp, '--gpus', '2,5', '--steps', '1', '--dry-run']), mock.patch.object(launcher.subprocess, 'check_output') as gpu, contextlib.redirect_stdout(capture):
                    launcher.main()
                report = json.loads(capture.getvalue())
                self.assertEqual(report['gpus'], [2, 5])
                self.assertEqual(report['config']['global_batch'], 2)
                self.assertEqual(report['config']['checkpoint_every'], 1)
                self.assertEqual(Path(report['conda_prefix']), project / 'envs' / model.lower())
                self.assertFalse(report['docker_used'])
                gpu.assert_not_called()
                self.assertFalse((project / 'runs').exists())

    def test_refuses_duplicate_gpus_invalid_length_and_input_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            self.fixture(project, 'XR1')
            for extra in [['--gpus', '0,0'], ['--steps', '0'], ['--output', str(project / 'models/xr1/stage2/new')]]:
                with self.subTest(extra=extra), mock.patch.object(sys, 'argv', ['train', 'XR1', '--project', tmp, '--dry-run', *extra]), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as exc:
                        launcher.main()
                    self.assertEqual(exc.exception.code, 2)

    def test_project_local_outputs_are_limited_to_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            self.fixture(project, 'XR1')
            config = ROOT / 'configs/conda-h10/XR1.json'
            for output, allowed in [(project / 'runs/example', True), (project / 'portable/new', False)]:
                argv = ['train', 'XR1', '--project', tmp, '--config', str(config), '--output', str(output), '--dry-run']
                with mock.patch.object(launcher, 'REPO', project), mock.patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    if allowed:
                        launcher.main()
                    else:
                        with self.assertRaises(SystemExit):
                            launcher.main()
                self.assertFalse(output.exists())

    def test_public_training_dispatch_is_conda_and_old_docker_modes_are_rejected(self):
        for model in launcher.MODELS:
            proc = subprocess.run([sys.executable, '-B', str(ROOT / 'tools/model_runtime.py'), 'train', model, '--', '--help'], text=True, capture_output=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn('--config', proc.stdout)
            self.assertNotIn('--image', proc.stdout)
        for args in [['portable/xr1/run.py', 'train'], ['portable/pi05/run.py', 'train'], ['portable/native/run.py', 'fastwam', 'train']]:
            proc = subprocess.run([sys.executable, '-I', '-B', str(ROOT / args[0]), *args[1:]], text=True, capture_output=True)
            self.assertEqual(proc.returncode, 2)
            self.assertIn('invalid choice', proc.stderr)
        for path in ['portable/psi0/run.py', 'portable/psi0/train.sh', 'portable/psi0/gpu/Dockerfile', 'portable/xr1/Dockerfile', 'portable/pi05/Dockerfile']:
            self.assertFalse((ROOT / path).exists())

    def test_published_workers_match_the_accepted_smoke_evidence(self):
        evidence = json.loads((ROOT / 'validation/conda-training/smoke-20261210.json').read_text())
        self.assertEqual({m['model'] for m in evidence['models']}, set(launcher.MODELS))
        for result in evidence['models']:
            path = ROOT / 'portable/conda_training/workers' / (launcher.MODELS[result['model']] + '.py')
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), result['validated_worker_sha256'])
            self.assertEqual(result['exit_code'], 0)
            self.assertEqual(result['optimizer_updates'], 2)
            self.assertTrue(result['checkpoint_saved'])


if __name__ == '__main__':
    unittest.main()
