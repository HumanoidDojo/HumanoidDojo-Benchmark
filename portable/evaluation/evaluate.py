#!/usr/bin/env python3
"""Evaluate a selected model/task with a newly generated random start each episode."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import signal
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from core import read, write, sha, verify, validate_model, validate_selection, validate_deadline, aggregate, grouped_summary, model_fingerprint, native_training_contract
from prepare import prepare
from configuration import configure, default_config, init_adapter
import execution
from formal_scoring import OBSERVER_REVISION, PROTOCOL, compact


def select_cases(tasks, episodes=1):
    if type(episodes) is not int or episodes < 1:
        raise ValueError('episodes must be a positive integer')
    # Index zero is only the private slot in each run's newly generated manifest.
    return [(task, 0) for task in tasks for _ in range(episodes)]


def local_config(path):
    path = Path(path).expanduser().absolute()
    if not path.is_file():
        raise ValueError('Evaluation configuration missing: '+str(path)+'. Run evaluate.py configure --help, then configure your installed runtime and scenes.')
    path = path.resolve(strict=True)
    local = read(path)
    for key in ('reference_runtime', 'scene_bundle', 'workspace', 'isaac_python'):
        p = Path(local[key])
        if not p.is_absolute() or (local.get('backend', 'docker') == 'docker' and ',' in str(p)):
            raise ValueError(key + ' must be an absolute path (legacy Docker paths cannot contain commas)')
        local[key] = str(p.resolve()) if key != 'isaac_python' else str(p.absolute())
    local.setdefault('backend', 'docker')  # Existing v1 configurations retain their explicit image workflow.
    if local['backend'] not in ('conda', 'docker'):
        raise ValueError('backend must be conda or docker')
    if type(local.get('gpu', 0)) is not int or local.get('gpu', 0) < 0:
        raise ValueError('gpu must be a nonnegative integer')
    return local


def model_config(args):
    if args.model_config:
        path = args.model_config.resolve(strict=True)
        model = read(path)
        if model.get('adapter_dir'):
            model['adapter_dir'] = str((path.parent/model['adapter_dir']).resolve(strict=True))
    else:
        models = read(HERE/'models.json')
        aliases = {'pi0.5': 'pi05', 'pi05': 'pi05', 'xr-1': 'XR1', 'xr1': 'XR1',
                   'psi0': 'Psi0', 'gr00t': 'GR00T', 'groot': 'GR00T', 'xiaomixr1': 'XiaomiXR1',
                   'fastwam': 'FastWAM', 'fast_wam': 'FastWAM', 'fast-wam': 'FastWAM'}
        key = aliases.get(args.model.lower(), args.model)
        if key not in models:
            raise ValueError('Unknown built-in model; available: ' + ', '.join(models)
                             + '. For your own trained model, use --model-config /absolute/path/model.json')
        model = copy.deepcopy(models[key])
    if getattr(args, 'policy_image', None):
        model['image'] = args.policy_image
    if getattr(args, 'policy_python', None):
        model['policy_python'] = str(args.policy_python.expanduser().absolute())
    if getattr(args, 'cuda_compat_lib', None):
        model['cuda_compat_lib'] = execution.compat_library(args.cuda_compat_lib)
    resources = dict(model.get('resources', {}))
    for binding in getattr(args, 'resource', []) or []:
        name, sep, path = binding.partition('=')
        if not sep or not name.isidentifier() or name in resources:
            raise ValueError('Use distinct --resource NAME=/absolute/path bindings')
        resource = Path(path)
        if not resource.is_absolute() or ',' in path:
            raise ValueError('Resource must be an absolute path without commas')
        resources[name] = str(resource.resolve(strict=True))
    for name, path in resources.items():
        resource = Path(path)
        if not resource.is_absolute() or not resource.exists():
            raise ValueError('Resource must exist at an absolute path: '+name)
        resources[name] = str(resource.resolve(strict=True))
    model['resources'] = resources
    return validate_model(model)


def image_id(image):
    return subprocess.check_output(['docker', 'image', 'inspect', '--format', '{{.Id}}', image], text=True).strip()


def training_checkpoint(path, model):
    """Accept a training output without inventing checkpoint files or statistics."""
    path = Path(path).expanduser().absolute()
    manifest = path/'checkpoint-manifest.json'
    if not manifest.is_file():
        return path, None
    row = read(manifest)
    if row.get('schema') != 'humanoiddojo-native-training-checkpoint-v1':
        raise ValueError('Unsupported training checkpoint manifest')
    if row.get('suite') != 'Main' or row.get('physical_action_dim') != 78:
        raise ValueError('Training output requires its native suite evaluator; this entry implements Main only')
    if model.get('checkpoint_format') and row.get('model') != model['checkpoint_format']:
        raise ValueError('Training checkpoint model differs from selected evaluation adapter')
    fps, horizon = native_training_contract(row)
    model['action_rate_hz'] = fps
    if row['model'] != 'FastWAM':
        model['action_horizon'] = horizon
    checkpoint = Path(row['checkpoint'])
    if not checkpoint.is_absolute():
        checkpoint = path/checkpoint
    required = set(model.get('required_resources', []))
    train_config = path/row.get('config', 'train-config.json')
    if train_config.is_file() and not model.get('cuda_compat_lib'):
        compat = read(train_config).get('cuda_compat_lib')
        if compat:
            model['cuda_compat_lib'] = execution.compat_library(compat)
    for name, value in row.get('resources', {}).items():
        # Only identical declared names are bridged. We never guess that a
        # training weight path is a tokenizer/backbone/normalization resource.
        if name in required and name not in model['resources']:
            resource = Path(value)
            if not resource.is_absolute():
                resource = path/resource
            model['resources'][name] = str(resource.resolve(strict=True))
    return checkpoint.resolve(strict=True), dict(path=str(manifest), sha256=sha(manifest),
                                                 evaluation_reload_validated=False)


def snapshot_checkpoint(path, model):
    root = path.resolve(strict=True)
    if not root.is_dir():
        raise ValueError('checkpoint must be a directory')
    from checkpoint_layout import validate_checkpoint
    validate_checkpoint(root, model)
    rows = []
    for p in sorted(root.rglob('*')):
        if p.is_symlink():
            raise ValueError('Checkpoint must contain local files, not symlinks: ' + str(p))
        if p.is_file():
            rows.append(dict(path=p.relative_to(root).as_posix(), bytes=p.stat().st_size, sha256=sha(p)))
    if not rows:
        raise ValueError('Checkpoint directory is empty')
    canonical = json.dumps([[r['path'], r['bytes'], r['sha256']] for r in rows], separators=(',', ':')).encode()
    return rows, hashlib.sha256(canonical).hexdigest()


def apply_stage_score(result, simulation):
    """Use only leaderboard evidence from the scheduled task, reset and seed."""
    stage_path = simulation/'stage-score.json'
    try:
        manifest = read(simulation/'episode_manifest.json')
        task, trial = result['internal_task'], result['trial']
        raw = f"{result['random_seed']}/{task}/{trial}".encode()
        seed = int.from_bytes(hashlib.sha256(raw).digest()[:8], 'big') & ((1 << 63)-1)
        if (manifest['seed'] != seed or manifest['trial'] != trial or manifest['task'] != task
                or manifest['initial_sha256'] != result['initial_state_sha256']
                or manifest['checkpoint_sha256'] != result['checkpoint_sha256']):
            raise ValueError('Collected episode differs from scheduled case')
        report = read(stage_path)
        if report.get('observer_revision') != result.get('observer_revision'):
            raise ValueError('Scoring evidence belongs to a different observer revision')
        score = compact(report)
        if report['runtime_snapshot']['task_id'] != task:
            raise ValueError('Score belongs to a different task')
        result['stage_score'] = dict(score, path=str(stage_path))
        if not result.get('error') and result['status'] in ('SUCCESS', 'FAILURE', 'REVIEW'):
            result['status'] = score['status']
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        result.update(status='ERROR', error=result.get('error') or str(error),
                      stage_score=dict(status='unavailable', error=str(error)))


def load_result(path):
    """Read results including metadata from runs made by earlier local versions."""
    row = read(path)
    run = path.parent
    if (run/'provenance.json').is_file():
        provenance = read(run/'provenance.json')
        row.setdefault('checkpoint_sha256', provenance.get('checkpoint_sha256'))
        if provenance.get('model_configuration'):
            row.setdefault('model_configuration_sha256', model_fingerprint(provenance['model_configuration'],
                provenance.get('policy_image'), provenance.get('adapter_files')))
        row.setdefault('rules_sha256', provenance.get('rules_sha256'))
    if 'model_configuration_sha256' not in row and (run/'model.json').is_file():
        row.setdefault('model_configuration_sha256', sha(run/'model.json'))
    if (run/'request.json').is_file():
        row.setdefault('max_seconds', read(run/'request.json')['max_control_steps']/50)
    if (run/'simulation/outcome.json').is_file():
        row['rules_sha256'] = read(run/'simulation/outcome.json').get('rules_sha256')
    return row


def mounts(command, paths):
    for src, dst, writable in paths:
        if ',' in str(src) or ',' in str(dst):
            raise ValueError('Commas in mount paths are not supported')
        command += ['--mount', f'type=bind,src={src},dst={dst}'+('' if writable else ',readonly')]


def docker_command(name, image, local, run, kind, model=None, checkpoint=None):
    command = ['docker', 'run', '--rm', '--pull', 'never', '--name', name, '--network', 'none',
               '--read-only', '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges',
               '--pids-limit', '1024', '--user', f'{os.getuid()}:{os.getgid()}',
               '--memory', '48g' if kind == 'policy' else '16g', '--shm-size', '2g',
               '--tmpfs', '/tmp:rw,exec,nosuid,size=4g,mode=1777', '--workdir', '/tmp',
               '--env', 'HOME=/tmp', '--env', 'OMP_NUM_THREADS=4',
               '--env', 'HF_HUB_OFFLINE=1', '--env', 'TRANSFORMERS_OFFLINE=1',
               '--env', 'PYTHONDONTWRITEBYTECODE=1']
    reference = Path(local['reference_runtime'])
    if kind == 'policy':
        command += ['--gpus', 'device='+str(local.get('gpu', 0))]
        paths = [(HERE, '/toolkit', False), (checkpoint, '/checkpoint', False),
                 (run/'model.json', '/run-config/model.json', False),
                 (reference/'runtime/xr1-741', '/reference', False),
                 (reference/'runtime/xr1-assets', '/xr', False),
                 (run/'exchange', '/exchange', True)]
        if model.get('source'):
            paths.append((HERE.parents[1]/model['source'], '/model-source', False))
        paths.append((HERE.parents[1]/'portable/psi0', '/psi0-support', False))
        for key, src in model.get('resources', {}).items():
            paths.append((Path(src), '/resources/'+key, False))
        for key, value in model.get('environment', {}).items():
            command += ['--env', key+'='+value]
        if model.get('adapter_dir'):
            paths.append((Path(model['adapter_dir']), '/plugin', False))
        mounts(command, paths)
        return command + [image, model.get('python', 'python'), '-I', '-B', '/toolkit/policy_worker.py']
    command += ['--env', 'MUJOCO_GL=disable', '--env', 'GUOBENCH_RENDER_SOCKET=/exchange/figure.sock']
    root = HERE.parents[1]
    mounts(command, [(HERE, '/repo/portable/evaluation', False), (reference, reference, False),
                     (root/'benchmark/manifests', '/repo/benchmark/manifests', False),
                     (root/'extensions/scoring', '/repo/extensions/scoring', False),
                     (root/'resources/scene-bundles', '/repo/resources/scene-bundles', False),
                     (root/'runtime/scene-bundles/full40-render-control/runtime_assets/tools',
                      '/repo/runtime/scene-bundles/full40-render-control/runtime_assets/tools', False),
                     (Path(local['workspace'])/'assets-manifest.json', Path(local['workspace'])/'assets-manifest.json', False),
                     (Path(local['workspace'])/'scenes', Path(local['workspace'])/'scenes', False),
                     (run, run, True), (run/'exchange', '/exchange', True)])
    return command + [image, 'python', '-I', '-B', '/repo/portable/evaluation/simulation_worker.py', '--request', str(run/'request.json')]


def run_case(args, local, model, checkpoint_rows, checkpoint_hash, sim_image, policy_image, public, trial):
    workspace = Path(local['workspace'])
    mapping = read(Path(local['scene_bundle'])/'task-numbering.json')['public_to_runtime']
    internal = validate_selection(public, trial, mapping)
    assets = read(workspace/'assets-manifest.json')
    if internal not in assets['tasks']:
        raise ValueError('Task not prepared; run prepare --tasks ' + public)
    asset = assets['tasks'][internal]
    verify(asset['model'], dict(bytes=Path(asset['model']).stat().st_size, sha256=asset['model_sha256']))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6]
    run = workspace/'runs'/f'{stamp}-{public}-random'
    run.mkdir(parents=True)
    (run/'exchange').mkdir()
    # Unix socket addresses are limited to ~108 bytes, including long workspaces.
    socket_alias = Path(tempfile.mkdtemp(prefix='dojo-eval-'))
    (socket_alias/'exchange').symlink_to(run/'exchange', target_is_directory=True)
    reference = Path(local['reference_runtime'])/'runtime/xr1-741'
    service = reference/'active/releases/outcome_compact_v2_20261202'
    random_seed = secrets.randbits(63)
    # Keep the random episode self-contained; never mutate shared task assets.
    assets = dict(protocol=assets['protocol'], tasks={internal: copy.deepcopy(asset)})
    assets['tasks'][internal]['cases'] = []
    write(run/'assets-manifest.json', assets)
    capture = read(reference/'deployment/config.json')
    capture.update(assets_manifest=str(run/'assets-manifest.json'), export_outcomes_only=False,
                   master_seed=random_seed)
    write(run/'capture-config.json', capture)
    native = local.get('backend', 'docker') == 'conda'
    runtime_paths = execution.context(local, model, args.checkpoint.resolve() if args.checkpoint else None,
                                      run, socket_alias/'exchange') if native else {}
    write(run/'model.json', dict(model, runtime_paths=runtime_paths) if native else model)
    descriptor = dict(id=model['name'], backend='external_adapter_v1', checkpoint_sha256=checkpoint_hash,
                      spec=dict(native_rate_hz=model['action_rate_hz'], action_horizon=model['action_horizon'],
                                raw_state_dim=model['state_dim'], input_joint_names=model['state_joint_names']),
                      joint_names=model['state_joint_names'])
    write(run/'checkpoint.json', descriptor)
    request = dict(run_dir=str(run), public_task=public, internal_task=internal, trial=trial,
                   random_seed=random_seed, initial_state_selection='fresh_spatial_randomization',
                   service_dir=str(service), capture_config=str(run/'capture-config.json'),
                   checkpoint_descriptor=str(run/'checkpoint.json'),
                   max_control_steps=validate_deadline(args.max_seconds),
                   scene_bundle=local['scene_bundle'], gpu=local.get('gpu', 0),
                   batch_dir=capture['batch_dir'], assets_manifest=capture['assets_manifest'],
                   render_socket=str(socket_alias/'exchange/figure.sock'), renderer_output=str(run/'renderer'),
                   policy_socket=str(socket_alias/'exchange/policy.sock') if native else '/exchange/policy.sock')
    write(run/'request.json', request)
    evidence = dict(public_task=public, internal_task=internal, trial=trial, model=model['name'],
                    initial_state_selection='fresh_spatial_randomization', random_seed=random_seed,
                    checkpoint=str(args.checkpoint.resolve()) if args.checkpoint else None,
                    checkpoint_sha256=checkpoint_hash, checkpoint_files=checkpoint_rows,
                    model_configuration=model, sim_image=sim_image, policy_image=policy_image,
                    backend=local.get('backend', 'docker'), runtime_paths=runtime_paths,
                    isaac_environment=local.get('isaac_environment'),
                    max_seconds=args.max_seconds, preflight_only=args.preflight_only,
                    scoring_protocol=PROTOCOL, observer_revision=OBSERVER_REVISION, rules_sha256=sha(service/'outcome_rules_v1/terminal_only_rules.json'),
                    toolkit_files={p.relative_to(HERE).as_posix(): sha(p) for p in sorted(HERE.rglob('*.py'))},
                    task_numbering_sha256=sha(Path(local['scene_bundle'])/'task-numbering.json'),
                    local_run=True, formal_baseline=False)
    if getattr(args, 'training_manifest', None):
        evidence['training_checkpoint_manifest'] = args.training_manifest
    if model.get('source'):
        source = HERE.parents[1]/model['source']
        evidence['source_files'] = {p.relative_to(source).as_posix(): sha(p) for p in sorted(source.rglob('*'))
                                    if p.is_file() and p.suffix in ('.py', '.json', '.yaml', '.toml')}
    evidence['resource_files'] = {}
    for name, root in model.get('resources', {}).items():
        root = Path(root)
        files = [root] if root.is_file() else sorted(root.rglob('*'))
        evidence['resource_files'][name] = {str(p.relative_to(root)) if root.is_dir() else p.name: sha(p)
                                          for p in files if p.is_file()}
    evidence['adapter_files'] = {'toolkit/'+name: digest for name, digest in evidence['toolkit_files'].items()}
    evidence['adapter_files'].update({'source/'+name: digest for name, digest in evidence.get('source_files', {}).items()})
    for resource_name, files in evidence['resource_files'].items():
        evidence['adapter_files'].update({'resources/'+resource_name+'/'+name: digest for name, digest in files.items()})
    if model.get('adapter_dir'):
        adapter = Path(model['adapter_dir'])
        evidence['adapter_files'].update({'plugin/'+p.relative_to(adapter).as_posix(): sha(p) for p in sorted(adapter.rglob('*.py'))})
    runtime_identity = dict(policy=policy_image, simulation=sim_image, renderer=local.get('isaac_environment')) if native else policy_image
    evidence['model_configuration_sha256'] = model_fingerprint(model, runtime_identity, evidence.get('adapter_files'))
    write(run/'provenance.json', evidence)
    names = {kind: 'dojo-eval-'+kind+'-'+uuid.uuid4().hex[:12] for kind in ('preflight', 'policy', 'simulation')}
    processes, logs = [], []
    failure = None
    outcome = None
    try:
        pre = (execution.command(local['sim_python'], 'simulation', '--request', run/'request.json', '--preflight')
               if native else docker_command(names['preflight'], sim_image, local, run, 'simulation')+['--preflight'])
        sim_env = execution.environment(paths=runtime_paths, python=local['sim_python']) if native else None
        if sim_env is not None:
            sim_env.update(MUJOCO_GL='disable', GUOBENCH_RENDER_SOCKET=request['render_socket'])
        with (run/'preflight.log').open('w') as log:
            proc = subprocess.Popen(pre, env=sim_env, start_new_session=True, stdout=log, stderr=subprocess.STDOUT)
            processes.append(proc)
            if proc.wait(timeout=300):
                raise RuntimeError('Preflight failed; inspect ' + str(run/'preflight.log'))
        print(json.dumps(dict(stage='preflight_passed', task=public, internal_task=internal,
                              random_seed=random_seed, run=str(run))), flush=True)
        if args.preflight_only:
            outcome = dict(status='PREFLIGHT_PASSED')
        else:
            policy_cmd = (execution.command(execution.policy_python(local, model), 'policy',
                          '--spec', run/'model.json', '--socket', request['policy_socket']) if native else
                          docker_command(names['policy'], policy_image, local, run, 'policy', model, args.checkpoint.resolve()))
            renderer_cmd = [local['isaac_python'], '-I', '-B', str(HERE/'renderer_worker.py'), '--request', str(run/'request.json')]
            sim_cmd = (execution.command(local['sim_python'], 'simulation', '--request', run/'request.json')
                       if native else docker_command(names['simulation'], sim_image, local, run, 'simulation'))
            write(run/'commands.json', dict(policy=policy_cmd, renderer=renderer_cmd, simulation=sim_cmd))
            env = dict(os.environ, OMNI_KIT_ACCEPT_EULA='YES', MUJOCO_GL='disable', PYTHONUNBUFFERED='1',
                       XDG_CACHE_HOME=str(workspace/'cache'))
            for key in ('PYTHONPATH', 'LD_PRELOAD', 'LD_LIBRARY_PATH', 'PYOPENGL_PLATFORM'):
                env.pop(key, None)
            for kind, command in (('renderer', renderer_cmd), ('policy', policy_cmd)):
                log = (run/(kind+'.log')).open('w')
                logs.append(log)
                if kind == 'renderer':
                    child_env = env
                elif native:
                    child_env = execution.environment(model, runtime_paths, local.get('gpu', 0), execution.policy_python(local, model))
                else:
                    child_env = None
                processes.append(subprocess.Popen(command, env=child_env, start_new_session=True,
                                                  stdout=log, stderr=subprocess.STDOUT))
            deadline = time.monotonic()+600
            while not ((run/'exchange/figure.sock').is_socket() and (run/'exchange/policy-ready.json').exists()):
                if any(p.poll() is not None for p in processes[-2:]):
                    raise RuntimeError('Model/renderer startup failed; inspect logs in ' + str(run))
                if time.monotonic() > deadline:
                    raise TimeoutError('Model/renderer startup timed out')
                time.sleep(.5)
            log = (run/'simulation.log').open('w')
            logs.append(log)
            simulation = subprocess.Popen(sim_cmd, env=sim_env, start_new_session=True, stdout=log, stderr=subprocess.STDOUT)
            processes.append(simulation)
            print(json.dumps(dict(stage='closed_loop_running', task=public, random_seed=random_seed, run=str(run))), flush=True)
            deadline = time.monotonic()+args.wall_timeout
            heartbeat = 0
            while simulation.poll() is None:
                if time.monotonic() > deadline:
                    raise TimeoutError('Simulation wall timeout')
                if processes[1].poll() is not None or (processes[2].poll() is not None and not (run/'simulation/outcome.json').exists()):
                    raise RuntimeError('Model or renderer exited before simulation completion')
                if time.monotonic() >= heartbeat and (run/'progress.json').exists():
                    print(json.dumps(read(run/'progress.json')), flush=True)
                    heartbeat = time.monotonic()+10
                time.sleep(.5)
            if simulation.returncode:
                raise RuntimeError('Simulation failed; inspect ' + str(run/'simulation.log'))
            outcome = read(run/'simulation/outcome.json')
            try:
                processes[2].wait(timeout=30)
            except subprocess.TimeoutExpired:
                raise RuntimeError('Policy did not stop after simulation disconnected')
    except BaseException as error:
        failure = type(error).__name__ + ': ' + str(error)
        print(failure, file=sys.stderr, flush=True)
    finally:
        for name in (() if native else names.values()):
            try:
                subprocess.run(['docker', 'stop', '--time', '5', name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20)
            except subprocess.SubprocessError:
                subprocess.run(['docker', 'kill', name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20)
        processes_stopped = execution.stop_processes(processes)
        for log in logs:
            log.close()
        shutil.rmtree(socket_alias)
        try:
            running = [] if native else subprocess.check_output(['docker', 'ps', '--format', '{{.Names}}'], text=True, timeout=10).splitlines()
            containers_stopped = not set(names.values()).intersection(running)
        except subprocess.SubprocessError:
            containers_stopped = False
        if not containers_stopped:
            failure = (failure + '; ' if failure else '') + 'Could not confirm that this run\'s containers stopped'
        initial = read(run/'initial-state/randomization.json') if (run/'initial-state/randomization.json').is_file() else {}
        result = dict(public_task=public, internal_task=internal, trial=trial, model=model['name'],
                      initial_state_selection=evidence['initial_state_selection'],
                      random_seed=random_seed,
                      initial_state_sha256=initial.get('state_sha256'),
                      spatial_episode_seed=initial.get('episode_seed'),
                      checkpoint_sha256=checkpoint_hash, model_configuration_sha256=evidence['model_configuration_sha256'],
                      max_seconds=args.max_seconds, preflight_only=args.preflight_only,
                      scoring_protocol=PROTOCOL, observer_revision=OBSERVER_REVISION, rules_sha256=evidence['rules_sha256'],
                      online_status=outcome.get('status') if outcome else None,
                      status='ERROR' if failure else outcome['status'] if outcome else 'ERROR',
                      outcome=outcome, error=failure, run=str(run), workers_stopped=containers_stopped and processes_stopped,
                      scope='Main leaderboard phase completion on selected episodes', formal_baseline=False)
        if not args.preflight_only:
            apply_stage_score(result, run/'simulation')
        write(run/'result.json', result)
        write(workspace/'latest-run.json', result)
    if failure and failure.startswith('KeyboardInterrupt'):
        raise KeyboardInterrupt(failure)
    print(json.dumps({k: result[k] for k in ('status', 'public_task', 'internal_task', 'random_seed', 'run', 'workers_stopped')}), flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('configure', 'init-adapter', 'export', 'tasks', 'models', 'prepare', 'run', 'summarize'))
    p.add_argument('--config', type=Path, default=default_config(), help='Machine configuration (default: runs/evaluation-config.json; HUMANOIDDOJO_EVAL_CONFIG overrides it)')
    p.add_argument('--reference-runtime', type=Path, help='Installed portable/xr1_h01 runtime directory (configure)')
    p.add_argument('--scene-bundle', type=Path, help='Assembled full40 delivery or its bundle/ directory (configure)')
    p.add_argument('--workspace', type=Path, help='Output directory disjoint from runtime and scenes (configure)')
    p.add_argument('--backend', choices=('conda', 'docker'), default=None, help='configure defaults to Conda; on run an explicit value overrides the saved backend')
    p.add_argument('--sim-python', type=Path, help='Conda simulator Python executable (configure or run override)')
    p.add_argument('--policy-python', type=Path, help='Explicit model Conda Python (configure or run); default: envs/<model>/bin/python')
    p.add_argument('--cuda-compat-lib', type=Path, help='Explicit model-only CUDA compatibility library directory containing libcuda.so.1')
    p.add_argument('--suite', type=str.capitalize, choices=('Main', 'Dex', 'Tac', 'Real'), default='Main', help='Suite backend; this entry currently implements Main only')
    p.add_argument('--isaac-python', type=Path, help='Isaac Sim Python 3.11 executable (configure or run override)')
    p.add_argument('--gpu', type=int, default=0, help='GPU index (configure)')
    p.add_argument('--sim-image', default='humanoiddojo-xr1-h01-sim:741-v1', help='Simulator image (configure)')
    p.add_argument('--output', type=Path, help='New adapter directory (init-adapter)')
    p.add_argument('--name', help='Arbitrary model display name (init-adapter)')
    p.add_argument('--from-model', help='Reuse a built-in loader in a generated custom config (init-adapter)')
    p.add_argument('--tasks', nargs='+')
    p.add_argument('--task')
    p.add_argument('--episodes', type=int, default=1, help='Fresh randomized episodes per task (default: 1)')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--model', default='XR1', help='Built-in adapter preset (default: XR1); use --model-config for a custom model')
    group.add_argument('--model-config', type=Path,
                       help='Custom adapter JSON; its model name does not need registration in models.json')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--resource', action='append', default=[], metavar='NAME=/absolute/path',
                   help='Read-only local model resource, e.g. qwen or clip; repeatable')
    p.add_argument('--policy-image', help='Explicit Docker runtime image override')
    p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--max-seconds', type=float, default=180)
    p.add_argument('--wall-timeout', type=float, default=3600)
    args = p.parse_args()
    try:
        if args.suite != 'Main':
            raise ValueError(args.suite + ' has a different observation/action/scoring contract; its native evaluator is not connected to this Main entry. See the suite capability registry.')
        if args.command == 'configure':
            required = ('reference_runtime', 'scene_bundle', 'workspace', 'isaac_python')
            missing = [name for name in required if getattr(args, name) is None]
            if missing:
                p.error('configure requires '+', '.join('--'+name.replace('_', '-') for name in missing))
            print(json.dumps(configure(args.config, reference_runtime=args.reference_runtime,
                  scene_bundle=args.scene_bundle, workspace=args.workspace, isaac_python=args.isaac_python,
                  gpu=args.gpu, sim_image=args.sim_image, backend=args.backend or 'conda',
                  sim_python=args.sim_python, policy_python=args.policy_python), indent=2))
            return 0
        if args.command == 'init-adapter':
            if args.output is None or args.name is None:
                p.error('init-adapter requires --output and --name')
            print(json.dumps(init_adapter(args.output, args.name, args.from_model), indent=2))
            return 0
        if args.command == 'models':
            print(json.dumps(read(HERE/'models.json'), indent=2))
            return 0
        if args.command == 'export':
            if not args.checkpoint or not args.output:
                p.error('export requires --checkpoint TRAINING_OUTPUT and --output NEW_EXPORT_DIRECTORY')
            model = model_config(args)
            output = args.output.expanduser().absolute()
            if output.exists():
                raise ValueError('Export output already exists; choose a new directory')
            # Use the model environment for its native serialization libraries.
            python = execution.policy_python({}, model)
            with tempfile.TemporaryDirectory(prefix='dojo-export-') as temporary:
                spec = Path(temporary)/'model.json'
                write(spec, model)
                return subprocess.run([python, '-I', '-B', str(HERE/'export_checkpoint.py'),
                    '--training-output', str(args.checkpoint.expanduser().absolute()),
                    '--model-config', str(spec), '--output', str(output)],
                    env=execution.environment(model, python=python)).returncode
        local = local_config(args.config)
        if args.backend is not None:
            local['backend'] = args.backend
        if local['backend'] == 'conda':
            if args.sim_python:
                local['sim_python'] = execution.executable(args.sim_python, 'sim-python')
            if args.isaac_python:
                local['isaac_python'] = execution.executable(args.isaac_python, 'isaac-python')
        bundle = Path(local['scene_bundle'])
        numbering = read(bundle/'task-numbering.json')['public_to_runtime']
        if args.command == 'tasks':
            assets = read(bundle/'assets-manifest.json')['tasks']
            print(json.dumps([dict(task=public, internal_task=internal, scene=assets[internal]['scene'],
                                  instruction=assets[internal]['prompt']) for public, internal in sorted(numbering.items())],
                             ensure_ascii=False, indent=2))
            return 0
        if args.command == 'summarize':
            runs = Path(local['workspace'])/'runs'
            rows = [load_result(path) for path in sorted(runs.glob('*/result.json'))] if runs.exists() else []
            rows = [row for row in rows if row.get('initial_state_selection') == 'fresh_spatial_randomization'
                    or row.get('scoring_protocol') == PROTOCOL]
            if args.task or args.tasks:
                rows = [row for row in rows if row['public_task'] in (args.tasks or [args.task])]
            print(json.dumps(grouped_summary(rows), ensure_ascii=False, indent=2))
            return 0
        tasks = args.tasks or ([args.task] if args.task else [f'H{i:02d}' for i in range(1, 11)] if args.command == 'prepare' else None)
        if not tasks or len(set(tasks)) != len(tasks) or args.tasks and args.task:
            p.error('Choose --task H02 or --tasks H01 H02 (without duplicates)')
        cases = select_cases(tasks, args.episodes if args.command == 'run' else 1)
        for task, trial in cases:
            validate_selection(task, trial, numbering)
        if args.command == 'prepare':
            print(json.dumps(prepare(local, tasks), ensure_ascii=False, indent=2))
            return 0
        validate_deadline(args.max_seconds)
        if not math.isfinite(args.wall_timeout) or args.wall_timeout <= 0:
            raise ValueError('wall-timeout must be positive and finite')
        model = model_config(args)
        if args.checkpoint:
            args.checkpoint, args.training_manifest = training_checkpoint(args.checkpoint, model)
        if not args.preflight_only:
            missing = set(model.get('required_resources', [])) - model['resources'].keys()
            if missing:
                raise ValueError('Missing local resources: ' + ', '.join('--resource '+k+'=/absolute/path' for k in sorted(missing)))
        if not args.preflight_only and not args.checkpoint:
            p.error('--checkpoint is required for closed-loop evaluation')
        checkpoint_rows, checkpoint_hash = snapshot_checkpoint(args.checkpoint, model) if args.checkpoint else ([], None)
        if local['backend'] == 'conda':
            local['sim_python'] = execution.executable(local.get('sim_python', HERE.parents[1]/'envs/eval-sim/bin/python'), 'sim-python')
            sim_image = execution.identity(local['sim_python'])
            policy_image = execution.identity(execution.policy_python(local, model)) if not args.preflight_only else None
            local['isaac_environment'] = execution.identity(local['isaac_python']) if not args.preflight_only else None
        else:
            if not model.get('image') and not args.preflight_only:
                raise ValueError('Legacy Docker requires a model image; use the Conda backend with --policy-python or declare image')
            sim_image = image_id(local['sim_image'])
            policy_image = image_id(model['image']) if not args.preflight_only else None
        request = dict(model=model['name'], checkpoint_sha256=checkpoint_hash, tasks=tasks,
                       episodes_per_task=args.episodes,
                       initial_state_selection='fresh_spatial_randomization',
                       max_seconds=args.max_seconds, action_rate_hz=model['action_rate_hz'],
                       sim_image=sim_image, policy_image=policy_image, backend=local['backend'], preflight_only=args.preflight_only)
        if args.dry_run:
            print(json.dumps(request, ensure_ascii=False, indent=2))
            return 0
        for task in tasks:
            if numbering[task] not in read(Path(local['workspace'])/'assets-manifest.json')['tasks']:
                raise ValueError('Task not prepared; run prepare --tasks ' + ' '.join(tasks))
        print(json.dumps(dict(stage='validated', **request)), flush=True)
        results = []
        for task, trial in cases:
            result = run_case(args, local, model, checkpoint_rows, checkpoint_hash, sim_image, policy_image, task, trial)
            results.append(result)
            if result['status'] == 'ERROR':
                break
        summary = aggregate(results, len(cases))
        write(Path(local['workspace'])/'latest-summary.json', summary)
        return 1 if any(r['status'] == 'ERROR' for r in results) else 0
    except (ValueError, OSError, KeyError, subprocess.SubprocessError) as error:
        print(type(error).__name__ + ': ' + str(error), file=sys.stderr)
        return 2


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    raise SystemExit(main())
