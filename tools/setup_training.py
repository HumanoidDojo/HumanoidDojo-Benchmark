"""Create one independent, version-pinned Conda training environment."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PROFILES = json.loads((ROOT / 'environments/conda/profiles.json').read_text())


def pinned_requirements(model):
    pins = {}
    for line in (ROOT / PROFILES[model]['requirements']).read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        name, version = line.split('==')
        if name in pins:
            raise ValueError('Duplicate package pin: ' + name)
        pins[name] = version
    return pins


def installation_plan(model, project, conda, wheelhouse=None, offline=False, clone=None):
    profile = PROFILES[model]
    prefix = project / 'envs' / model.lower()
    py = prefix / 'bin/python'
    create = [conda, 'create', '-y', '--copy', '--prefix', str(prefix)]
    if offline:
        create += ['--offline']
    if clone:
        create += ['--clone', str(clone)]
        return prefix, [create]
    create += ['--override-channels', '-c', 'defaults', '-c', 'nvidia',
               'python=' + profile['python'], 'pip', 'cuda-toolkit=' + profile['cuda_toolkit']]
    base = [str(py), '-I', '-m', 'pip', 'install', '--no-deps', '--no-build-isolation']
    if offline:
        base += ['--no-index']
    if wheelhouse:
        base += ['--find-links', str(wheelhouse)]
    pins = pinned_requirements(model)
    build_names = {'pip', 'setuptools', 'wheel', 'packaging', 'ninja', 'psutil'}
    torch_names = {'torch', 'torchvision', 'torchaudio', 'torchcodec'}
    extension_names = {'deepspeed', 'flash-attn'}
    vendor_names = {name for name in pins if name.startswith('tensorrt')}
    commands = [create]
    for names in [build_names, set(pins) - build_names - torch_names - extension_names - vendor_names,
                  torch_names, vendor_names, extension_names]:
        requirements = [f'{name}=={pins[name]}' for name in sorted(names) if name in pins]
        if requirements:
            selected = list(base)
            if names is torch_names and not offline:
                selected += ['--extra-index-url', profile['torch_index']]
            if names is vendor_names:
                # NVIDIA source stubs fetch the pinned binary wheels through a
                # PEP 517 backend. Disabling isolation here requires an absent
                # wheel_stub.buildapi in an otherwise clean Conda prefix.
                selected.remove('--no-build-isolation')
                if not offline:
                    selected += ['--extra-index-url', 'https://pypi.nvidia.com']
            commands.append(selected + requirements)
    return prefix, commands


def patch_deepspeed(prefix):
    script = ROOT / 'portable/conda_training/patch_deepspeed.py'
    subprocess.run([str(prefix / 'bin/python'), '-I', str(script),
                    '--receipt', str(prefix / 'deepspeed-patch.json')], check=True)


def cuda_build_environment(env, cuda_home):
    """Expose NVIDIA Conda's target layout to host C++ and linker tools."""
    env = dict(env)
    home = Path(cuda_home)
    includes = [home/'include', home/'targets/x86_64-linux/include']
    libraries = [home/'lib64', home/'lib', home/'targets/x86_64-linux/lib']
    for key, paths in [('CPATH', includes), ('LIBRARY_PATH', libraries)]:
        values = [str(path) for path in paths if path.is_dir()]
        if env.get(key):
            values.append(env[key])
        if values:
            env[key] = os.pathsep.join(values)
    return env


def install(model, args):
    project = args.project.resolve()
    prefix, commands = installation_plan(model, project, args.conda, args.wheelhouse,
                                         args.offline, args.clone_from)
    if args.dry_run:
        print(json.dumps({'model': model, 'prefix': str(prefix), 'commands': commands,
                          'post_install': ['pin verification', 'pip check', 'native extension setup'],
                          'training_started': False}, indent=2))
        return
    if shutil.which(args.conda) is None:
        raise ValueError('Conda is not on PATH; install Miniconda or pass --conda /path/to/conda')
    marker = prefix / '.dojo-setup.json'
    if prefix.exists() and (not args.resume or not marker.is_file() or json.loads(marker.read_text())['model'] != model):
        raise ValueError('Environment exists. Use a new --project, or --resume this installer\'s own prefix.')
    install_env = dict(os.environ)
    cache = project / 'runs/.cache/training-install' / model.lower()
    for key, directory in [('TMPDIR', cache/'tmp'), ('PIP_CACHE_DIR', cache/'pip')]:
        install_env[key] = install_env.get(key) or str(directory)
        Path(install_env[key]).expanduser().mkdir(parents=True, exist_ok=True)
    if not prefix.exists():
        prefix.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(commands[0], env=install_env, check=True)
        marker.write_text(json.dumps({'model': model, 'status': 'created'}) + '\n')
    env = dict(install_env, CUDA_HOME=str(args.cuda_home.resolve() if args.cuda_home else prefix),
               PATH=str(prefix / 'bin') + ':' + os.environ.get('PATH', ''),
               DS_BUILD_OPS='0', FLASH_ATTENTION_FORCE_BUILD='TRUE',
               MAX_JOBS=os.environ.get('MAX_JOBS', '4'), PYTHONNOUSERSITE='1')
    for key in ['PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV', 'LD_PRELOAD']:
        env.pop(key, None)
    env = cuda_build_environment(env, env['CUDA_HOME'])
    for command in commands[1:]:
        subprocess.run(command, env=env, check=True)
    if PROFILES[model]['deepspeed_patch']:
        patch_deepspeed(prefix)
    py = str(prefix / 'bin/python')
    subprocess.run([py, '-I', '-c', 'import platform,sys; assert platform.python_version() == sys.argv[1], platform.python_version()', PROFILES[model]['python']], env=env, check=True)
    # Compare effective metadata, not an unordered list of duplicate dist-info trees.
    pins = pinned_requirements(model)
    check = "import importlib.metadata as m,json,sys; from packaging.specifiers import SpecifierSet; pins=json.loads(sys.argv[1]); bad={k:[v,m.version(k)] for k,v in pins.items() if not SpecifierSet('=='+v).contains(m.version(k))}; print(json.dumps(bad)); sys.exit(bool(bad))"
    subprocess.run([py, '-I', '-c', check, json.dumps(pins)], env=env, check=True)
    subprocess.run([py, '-I', '-m', 'pip', 'check'], env=env, check=True)
    subprocess.run([py, '-I', '-c', 'import torch,sys; assert torch.version.cuda == sys.argv[1], (torch.__version__,torch.version.cuda)', PROFILES[model]['cuda_toolkit']], env=env, check=True)
    if model == 'XiaomiXR1':
        cache = prefix / 'native-extensions'
        cache.mkdir(exist_ok=True)
        env['TORCH_EXTENSIONS_DIR'] = str(cache)
        # Build with this environment's Torch/CUDA ABI, never copy a foreign binary.
        subprocess.run([py, '-I', '-c', 'from deepspeed.ops.op_builder import FusedAdamBuilder; FusedAdamBuilder().load(verbose=True)'], env=env, check=True)
    marker.write_text(json.dumps({'model': model, 'status': 'installed_pending_training_validation',
                                 'prefix': str(prefix), 'docker_used': False}, indent=2) + '\n')
    print(f'Installed {model}. Activate with: conda activate "{prefix}"')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', choices=[*PROFILES, 'all'])
    p.add_argument('--project', type=Path, default=ROOT)
    p.add_argument('--conda', default='conda')
    p.add_argument('--wheelhouse', type=Path)
    p.add_argument('--cuda-home', type=Path, help='Optional matching CUDA toolkit for rebuilding native extensions')
    p.add_argument('--offline', action='store_true')
    p.add_argument('--clone-from', type=Path, help='Copy an existing validated Conda prefix instead of reinstalling packages')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    if a.offline and not (a.wheelhouse or a.clone_from):
        p.error('--offline requires --wheelhouse or --clone-from; Conda packages must also be cached')
    if a.clone_from and a.model == 'all':
        p.error('--clone-from selects one model-specific environment')
    for model in PROFILES if a.model == 'all' else [a.model]:
        install(model, a)


if __name__ == '__main__':
    main()
