"""Install explicit Conda workers, reusing each model's training environment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
MODELS = ('XR1', 'Psi0', 'pi05', 'GR00T', 'FastWAM', 'XiaomiXR1')
PYTHONS = {'sim': '3.11.18', 'isaac': '3.11.18'}
SIM = ROOT/'environments/conda/sim'
OWNER = '.dojo-evaluation-owner.json'


def owner_identity(prefix, target):
    return dict(schema='humanoiddojo-shared-evaluation-installer-v1', prefix=str(prefix),
                target=target, python=PYTHONS[target],
                requirements_sha256=hashlib.sha256(
                    (ROOT/'environments/conda'/target/'requirements.txt').read_bytes()).hexdigest())


def read_owner(prefix, target):
    marker = prefix/OWNER
    if not marker.is_file() or marker.is_symlink():
        raise ValueError('Cannot resume an environment not owned by this installer: '+str(prefix))
    owner = json.loads(marker.read_text())
    if any(owner.get(key) != value for key, value in owner_identity(prefix, target).items()):
        raise ValueError('Resume target, Python, prefix, or requirements differ from the owned installation; use a new --project')
    if owner.get('status') not in ('installing', 'failed', 'complete') or not (prefix/'bin/python').is_file():
        raise ValueError('Owned environment is incomplete or has an invalid installation status: '+str(prefix))
    return owner


def save_owner(prefix, owner, status, error=None):
    owner = dict(owner, status=status, updated_utc=datetime.now(timezone.utc).isoformat())
    owner.pop('last_error', None)
    if error is not None:
        owner['last_error'] = type(error).__name__+': '+str(error)
    marker = prefix/OWNER
    temporary = marker.with_suffix('.tmp')
    temporary.write_text(json.dumps(owner, indent=2)+'\n')
    temporary.replace(marker)
    return owner


def sim_runtime_directory(project, source=None):
    project = Path(project).expanduser().absolute()
    lock = json.loads((SIM/'runtime-lock.json').read_text())
    default = Path(project)/'runs/.cache/evaluation-install/sim-runtime'/lock['artifact']['directory']
    return default if source is None or Path(source).suffix == '.zip' else Path(source).expanduser().absolute()


def verify_sim_runtime(runtime):
    """Fail before environment creation if the original cp311 build is absent."""
    runtime = Path(runtime)
    lock = json.loads((SIM/'runtime-lock.json').read_text())
    if not (runtime/'manifest.json').is_file():
        raise ValueError('The verified CPython 3.11 simulation runtime is required: '+str(runtime)+
                         '. Supply --sim-runtime /path/to/'+lock['artifact']['filename']+
                         ' (or its extracted directory). See environments/conda/sim/README.md; '
                         'ONNX Runtime 1.32.0 build fab30a4 is not replaced from PyPI.')
    for name, expected in [('manifest.json', lock['manifest_sha256']),
                           ('requirements.txt', lock['requirements_sha256'])]:
        if hashlib.sha256((runtime/name).read_bytes()).hexdigest() != expected:
            raise ValueError('Simulation runtime lock mismatch: '+name)
    for row in lock['packages']:
        wheel = runtime/'wheelhouse'/row['filename']
        if not wheel.is_file() or wheel.stat().st_size != row['bytes'] or hashlib.sha256(wheel.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError('Simulation runtime wheel is missing or differs: '+row['filename'])
    return runtime


def materialize_sim_runtime(project, source=None):
    target = sim_runtime_directory(project, source)
    if source is not None and Path(source).suffix == '.zip':
        source = Path(source).expanduser().absolute()
        lock = json.loads((SIM/'runtime-lock.json').read_text())
        if not source.is_file() or source.stat().st_size != lock['artifact']['bytes'] or hashlib.sha256(source.read_bytes()).hexdigest() != lock['artifact']['sha256']:
            raise ValueError('Simulation runtime archive differs from the pinned release artifact: '+str(source))
        if not target.exists():
            with zipfile.ZipFile(source) as archive:
                for name in archive.namelist():
                    parts = Path(name).parts
                    if not parts or parts[0] != lock['artifact']['directory'] or '..' in parts or Path(name).is_absolute():
                        raise ValueError('Unexpected archive member: '+name)
                target.parent.mkdir(parents=True, exist_ok=True)
                archive.extractall(target.parent)
    return verify_sim_runtime(target)


def installation_plan(target, project, conda='conda', offline=False, wheelhouse=None, sim_runtime=None):
    project = Path(project).expanduser().absolute()
    if target in MODELS:
        cmd = [sys.executable, '-I', '-B', str(ROOT/'tools/setup_training.py'), target,
               '--project', str(project), '--conda', conda]
        if offline:
            cmd += ['--offline']
        if wheelhouse:
            cmd += ['--wheelhouse', str(wheelhouse)]
        return project/'envs'/target.lower(), [cmd]
    if target not in PYTHONS:
        raise ValueError('Unknown evaluation environment: '+target)
    prefix = project/'envs'/('eval-'+target)
    create = [conda, 'create', '-y', '--copy', '--prefix', str(prefix),
              '--override-channels', '-c', 'defaults', 'python='+PYTHONS[target], 'pip']
    if offline:
        create += ['--offline']
    pip = [str(prefix/'bin/python'), '-I', '-m', 'pip', 'install']
    if target == 'sim':
        # The retained ONNX Runtime build is cp311 and unavailable on public
        # PyPI. Only the verified project-derived wheels may satisfy this plan.
        runtime = sim_runtime_directory(project, sim_runtime)
        pip += ['--no-index', '--require-hashes', '--find-links', str(runtime/'wheelhouse')]
    elif offline:
        pip += ['--no-index']
    elif target == 'isaac':
        pip += ['--extra-index-url', 'https://pypi.nvidia.com']
    if wheelhouse and target != 'sim':
        pip += ['--find-links', str(wheelhouse)]
    pip += ['-r', str(ROOT/'environments/conda'/target/'requirements.txt')]
    commands = [create, pip, [str(prefix/'bin/python'), '-I', '-m', 'pip', 'check']]
    if target == 'sim':
        commands.append([str(prefix/'bin/python'), '-I', '-B', str(SIM/'verify_runtime.py'),
                         '--runtime', str(runtime), '--lock', str(SIM/'runtime-lock.json')])
    return prefix, commands


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', choices=('sim', 'isaac', *MODELS, 'all'))
    parser.add_argument('--project', type=Path, default=ROOT)
    parser.add_argument('--conda', default='conda')
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--wheelhouse', type=Path)
    parser.add_argument('--sim-runtime', type=Path,
                        help='Verified project-derived CPython 3.11 runtime ZIP or extracted directory; required for sim')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--resume', action='store_true',
                        help='Retry an owned sim/isaac installation; does not resume model training')
    args = parser.parse_args(argv)
    args.project = args.project.expanduser().absolute()
    if args.resume and args.target in MODELS:
        raise ValueError('--resume here is for shared sim/isaac installation only; use tools/setup_training.py for model-environment setup; this flag does not resume a training checkpoint')
    targets = ('sim', 'isaac', *MODELS) if args.target == 'all' else (args.target,)
    for target in targets:
        prefix, commands = installation_plan(target, args.project, args.conda, args.offline, args.wheelhouse, args.sim_runtime)
        owner = None
        resuming = target in PYTHONS and prefix.exists() and args.resume
        if resuming:
            owner = read_owner(prefix, target)
            commands = commands[1:]  # Never rerun conda create over an owned prefix.
        report = dict(target=target, prefix=str(prefix), commands=commands,
                      resumed_owned_shared_environment=resuming,
                      policy_environment='shared with training' if target in MODELS else None,
                      system_dependencies=['NVIDIA driver and Vulkan/EGL for Isaac',
                                           'libGL/libEGL, FFmpeg and zstd installed separately'],
                      validation='Installation only; no scene, checkpoint, or GPU rollout acceptance')
        if target == 'sim':
            report['simulation_runtime'] = dict(python_abi='cp311', project_derived_distribution=True,
                lock=str(SIM/'runtime-lock.json'), source=str(args.sim_runtime) if args.sim_runtime else None,
                public_pypi_fallback=False)
        install_env = os.environ.copy()
        if target in PYTHONS:
            # Isaac's wheel unpacking is multi-GB. Keep installer-only
            # temporary/cache storage on the selected project filesystem.
            install_env.setdefault('TMPDIR', str(args.project/'runs/.cache/evaluation-install/tmp'))
            install_env.setdefault('PIP_CACHE_DIR', str(args.project/'runs/.cache/evaluation-install/pip'))
            report['installer_storage'] = {key:install_env[key] for key in ('TMPDIR', 'PIP_CACHE_DIR')}
        print(json.dumps(report, indent=2), flush=True)
        if args.dry_run:
            continue
        if target == 'sim':
            materialize_sim_runtime(args.project, args.sim_runtime)
        if target in MODELS and (prefix/'bin/python').is_file():
            # Never reinstall or mutate an existing training environment here.
            training_marker = prefix/'.dojo-setup.json'
            if training_marker.is_file():
                state = json.loads(training_marker.read_text())
                if state.get('model') != target or state.get('status') != 'installed_pending_training_validation':
                    raise ValueError('Model environment installation is incomplete or belongs to a different model. '
                                     'Retry the model installer: tools/setup_training.py '+target+
                                     ' --project '+str(args.project)+' --resume')
            print(json.dumps(dict(status='reused_existing_training_environment', python=str(prefix/'bin/python'))))
            continue
        if prefix.exists() and not resuming:
            raise ValueError('Environment already exists; refusing to overwrite: '+str(prefix)+
                             '. Use --resume only for a shared environment owned by this installer.')
        if not resuming and shutil.which(args.conda) is None:
            raise ValueError('Conda is not on PATH; use --conda /absolute/path/conda')
        prefix.parent.mkdir(parents=True, exist_ok=True)
        if target in PYTHONS:
            for key in ('TMPDIR', 'PIP_CACHE_DIR'):
                Path(install_env[key]).mkdir(parents=True, exist_ok=True)
        if resuming:
            owner = save_owner(prefix, dict(owner, attempts=owner.get('attempts', 1)+1), 'installing')
        try:
            for command in commands:
                subprocess.run(command, check=True, env=install_env)
                if target in PYTHONS and owner is None:
                    # Conda creation succeeded. Claim ownership before any
                    # network/pip work so failed downloads are safely retryable.
                    owner = save_owner(prefix, dict(owner_identity(prefix, target), attempts=1), 'installing')
        except (OSError, subprocess.SubprocessError) as error:
            if owner is not None:
                save_owner(prefix, owner, 'failed', error)
            raise
        if owner is not None:
            save_owner(prefix, owner, 'complete')
        (prefix/'dojo-evaluation-install.json').write_text(json.dumps(report, indent=2)+'\n')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        print(type(error).__name__+': '+str(error), file=sys.stderr)
        raise SystemExit(2)
