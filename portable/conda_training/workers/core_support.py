"""CPU-only contracts shared by the three native training workers.

This module does not import a model, create a CUDA context, or start training.
"""
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def validate_config(config, model):
    c = dict(config)
    if c.get('model') != model:
        raise ValueError('Worker/model mismatch')
    if c.get('resume') or c.get('resume_checkpoint'):
        raise ValueError('Resume is not supported by this adapter; use a fresh output')
    world = c.get('world_size', c.get('gpus'))
    if isinstance(world, list):
        world = len(world)
    c['world_size'] = world
    for name in ('world_size', 'steps', 'seed', 'global_batch', 'per_device_batch',
                 'gradient_accumulation_steps', 'checkpoint_every', 'action_horizon'):
        value = c.get(name)
        minimum = 0 if name == 'seed' else 1
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f'{name} must be an integer >= {minimum}')
    if c['seed'] >= 2**32:
        raise ValueError('seed must fit uint32')
    if c['global_batch'] != world * c['per_device_batch'] * c['gradient_accumulation_steps']:
        raise ValueError('global_batch must equal world_size * per_device_batch * gradient_accumulation_steps')
    expected = {'Psi0': 30, 'XR1': 30, 'pi05': 16}[model]
    if c['action_horizon'] != expected:
        raise ValueError(f'{model} requires action_horizon={expected}')
    if model == 'pi05' and c['gradient_accumulation_steps'] != 1:
        raise ValueError('pi05 uses a sharded global batch; gradient accumulation is not implemented')
    lr = c.get('learning_rate')
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr <= 0:
        raise ValueError('learning_rate must be finite and positive')
    return c


def load_config(model, path='/output/train-config.json'):
    return validate_config(read(path), model)


def require_file(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError('Required nonempty file: ' + str(path))
    return path


def feature(info, key, width):
    if info.get('features', {}).get(key, {}).get('shape') != [width]:
        raise ValueError(f'Native view must contain {key} with shape [{width}]')


def native_view(root, *, fps, columns):
    root = Path(root)
    info = read(require_file(root / 'meta/info.json'))
    if info.get('fps') != fps or info.get('codebase_version') != 'v2.1':
        raise ValueError(f'Expected a LeRobot v2.1 {fps} Hz native view')
    for key in ('total_frames', 'total_episodes'):
        if not isinstance(info.get(key), int) or info[key] < 1:
            raise ValueError('Empty or invalid native view: ' + key)
    for key, width in columns.items():
        feature(info, key, width)
    for name in ('tasks.jsonl', 'episodes.jsonl'):
        require_file(root / 'meta' / name)
    if not (root / 'data').is_dir() or not (root / 'videos').is_dir():
        raise ValueError('A complete native view needs data/ and videos/')
    return info


def require_full_batch(report, config):
    """Reject native drop_last loaders that could otherwise repeat no batches."""
    frames = report.get('frames')
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < config['global_batch']:
        raise ValueError(f'Training view needs at least one global batch '
                         f'({config["global_batch"]} frames); metadata reports {frames}')


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def exact_replace(path, old, new):
    path = Path(path)
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError('Unsupported source version (patch context differs): ' + str(path))
    path.write_text(text.replace(old, new))


def torchrun(worker, world_size):
    env = dict(os.environ, NCCL_SOCKET_IFNAME='lo', GLOO_SOCKET_IFNAME='lo')
    subprocess.run([sys.executable, '-B', '-m', 'torch.distributed.run',
                    '--nnodes=1', f'--nproc-per-node={world_size}',
                    '--standalone',
                    str(worker), '--rank-worker'], env=env, check=True)


def fresh_run(path='/output/run'):
    path = Path(path)
    if path.exists():
        raise FileExistsError('Fresh training output required: ' + str(path))
    path.mkdir(parents=True)
    return path


def environment():
    os.environ.update(HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                      TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                      PYTHONDONTWRITEBYTECODE='1')
