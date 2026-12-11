"""Explicit native worker paths and lifecycle; no model imports in the launcher."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def executable(value, label):
    # Do not resolve interpreter symlinks: a venv needs its original prefix.
    path = Path(value).expanduser().absolute()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(label + ' must name an existing executable: ' + str(path))
    return str(path)


def policy_python(local, model):
    return executable(model.get('policy_python') or local.get('policy_python') or
                      REPO/'envs'/model.get('checkpoint_format', model['name']).lower()/'bin/python',
                      'policy-python')


def identity(python):
    """Record actual selected Python and installed packages without importing ML."""
    python = executable(python, 'worker Python')
    script = ('import importlib.metadata,json,platform,sys; '
              'print(json.dumps(dict(version=sys.version, prefix=sys.prefix, platform=platform.platform(), '
              'packages=sorted((d.metadata.get("Name", ""), d.version) '
              'for d in importlib.metadata.distributions()))))')
    result = json.loads(subprocess.check_output([python, '-I', '-B', '-c', script], text=True, timeout=60))
    result['python'] = python
    canonical = json.dumps(result, sort_keys=True, separators=(',', ':')).encode()
    result['sha256'] = hashlib.sha256(canonical).hexdigest()
    return result


def context(local, model, checkpoint, run, exchange):
    reference = Path(local['reference_runtime'])
    return dict(checkpoint=str(checkpoint) if checkpoint else '',
                source=str(REPO/model['source']) if model.get('source') else '',
                reference=str(reference/'runtime/xr1-741'),
                xr=str(reference/'runtime/xr1-assets'),
                tokenizer=model.get('resources', {}).get('tokenizer', ''),
                resources=model.get('resources', {}),
                adapter_dir=model.get('adapter_dir', ''),
                scratch=str(run/'scratch'), exchange=str(exchange))


def compat_library(value):
    path = Path(value).expanduser().resolve(strict=True)
    if not path.is_dir() or not (path/'libcuda.so.1').is_file():
        raise ValueError('cuda-compat-lib must contain libcuda.so.1: '+str(path))
    return str(path)


def environment(model=None, paths=None, gpu=None, python=None):
    env = dict(os.environ)
    for key in ('PYTHONPATH', 'PYTHONHOME', 'LD_PRELOAD', 'LD_LIBRARY_PATH', 'PYOPENGL_PLATFORM'):
        env.pop(key, None)
    env.update(HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               WANDB_MODE='disabled', PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
               TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4')
    libraries = []
    if python:
        prefix = Path(python).absolute().parent.parent
        env.update(CONDA_PREFIX=str(prefix), PATH=str(prefix/'bin')+os.pathsep+env.get('PATH', ''))
        libraries.append(str(prefix/'lib'))
        if (prefix/'bin/nvcc').is_file():
            env['CUDA_HOME'] = str(prefix)
    if (model or {}).get('cuda_compat_lib'):
        libraries.insert(0, compat_library(model['cuda_compat_lib']))
    if gpu is not None:
        env.update(CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID')
    for key, value in (model or {}).get('environment', {}).items():
        if paths and value.startswith('/xr/'):
            value = str(Path(paths['xr'])/value.removeprefix('/xr/'))
        if key == 'LD_LIBRARY_PATH':
            libraries.insert(0, value)
        else:
            env[key] = value
    if libraries:
        env['LD_LIBRARY_PATH'] = os.pathsep.join(libraries)
    if paths:
        scratch = Path(paths['scratch'])
        scratch.mkdir(parents=True, exist_ok=True)
        env.update(TMPDIR=str(scratch), HF_HOME=str(scratch/'huggingface'))
    return env


def command(python, worker, *arguments):
    return [executable(python, worker+' Python'), '-I', '-B', str(HERE/(worker+'_worker.py')),
            *map(str, arguments)]


def stop_processes(processes, timeout=30):
    """Stop only process groups started by this launch, including grandchildren."""
    groups = [p.pid for p in processes]
    for pid in groups:
        try:
            os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    for process in processes:
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=timeout)
    # A child may outlive its exited group leader; ensure the group is gone.
    for pid in groups:
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    return all(p.poll() is not None for p in processes)
