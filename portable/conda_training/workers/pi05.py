"""Full OpenPI pi0.5 training on a prepared G1 SONIC LeRobot view.

The native JAX train_step, optimizer, EMA, sharding and checkpoint code are used
without a fixed batch replay. Each optimizer update consumes the next shuffled
batch from the complete user-selected view.
"""
from pathlib import Path
import dataclasses
import functools
import logging
import math
import os
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core_support import (environment, load_config, load_module, native_view,
                          read, require_file, require_full_batch, write)


def source_roots(source='/source', lerobot='/lerobot'):
    source = Path(source)
    candidates = (source, source / 'external/openpi')
    openpi = next((p for p in candidates if (p / 'src/openpi/training/config.py').is_file()), None)
    if openpi is None:
        raise ValueError('/source needs src/openpi/ or external/openpi/src/openpi/')
    candidates = (source / 'external/lerobot', Path(lerobot))
    lerobot_root = next((p for p in candidates if (p / 'lerobot/common/datasets/lerobot_dataset.py').is_file()), None)
    if lerobot_root is None:
        raise ValueError('Explicit LeRobot v2.1 source required in /source/external/lerobot or /lerobot')
    require_file(openpi / 'scripts/train.py')
    require_file(openpi / 'packages/openpi-client/src/openpi_client/image_tools.py')
    text = (openpi / 'src/openpi/training/config.py').read_text()
    if 'class LeRobotG1SonicDataConfig' not in text or 'pi05_office_o01_o10_50hz' not in text:
        raise ValueError('OpenPI source needs the repository-pinned G1 SONIC training extension')
    return openpi, lerobot_root


def preflight(data='/data', source='/source', weights='/weights',
              tokenizer='/tokenizer', binding='/binding', lerobot='/lerobot'):
    info = native_view(data, fps=50, columns={'observation.state': 43,
        'action.motion_token': 64, 'teleop.left_hand_joints': 7, 'teleop.right_hand_joints': 7})
    if 'observation.images.ego_view' not in info['features']:
        raise ValueError('pi05 requires observation.images.ego_view')
    source_roots(source, lerobot)
    require_file(Path(tokenizer) / 'paligemma_tokenizer.model')
    stats = read(require_file(Path(binding) / 'norm_stats.json')).get('norm_stats', {})
    for field, width in [('state', 43), ('actions', 78)]:
        for name in ('mean', 'std', 'q01', 'q99'):
            values = stats.get(field, {}).get(name, [])
            if len(values) != width or not all(isinstance(v, (float, int)) and math.isfinite(v) for v in values):
                raise ValueError(f'Invalid train-view normalization: {field}.{name}')
    if not Path(weights).is_dir() or not any(Path(weights).iterdir()):
        raise ValueError('/weights must be the downloaded OpenPI pi05_base params directory')
    return {'episodes': info['total_episodes'], 'frames': info['total_frames'],
            'state_dim': 43, 'action_dim': 78, 'model_dim': 80, 'action_horizon': 16,
            'normalization': 'explicit /binding/norm_stats.json; train-view-only statistics required',
            'sampling': 'native shuffled complete dataset', 'resume_supported': False}


def activate(openpi, lerobot):
    sys.path[:0] = [str(openpi / 'src'), str(openpi / 'packages/openpi-client/src'), str(lerobot)]
    import openpi as model_package
    import lerobot as dataset_package
    if not Path(model_package.__file__).resolve().is_relative_to(openpi):
        raise RuntimeError('OpenPI imported outside the explicit source')
    if not Path(dataset_package.__file__).resolve().is_relative_to(lerobot):
        raise RuntimeError('LeRobot imported outside the explicit source')
    # Bind the upstream tokenizer resource by meaning, rather than allowing a
    # cloud URL/cache fallback. A prepatched portable source is also accepted.
    import openpi.shared.download as download

    def local_resource(url, **kwargs):
        if str(url) == 'gs://big_vision/paligemma_tokenizer.model':
            return Path('/tokenizer/paligemma_tokenizer.model')
        path = Path(url)
        if not path.is_absolute() or not any(path.is_relative_to(root) for root in
                (Path('/data'), Path('/weights'), Path('/output'), Path('/tokenizer'))):
            raise ValueError('Only explicit local training resources are supported: ' + str(url))
        return path.resolve(strict=True)

    download.maybe_download = local_resource
    from openpi.models.tokenizer import PaligemmaTokenizer
    original_tokenize = PaligemmaTokenizer.tokenize

    def tokenize(self, prompt, state=None):
        import numpy as np
        cleaned = prompt.strip().replace('_', ' ').replace('\n', ' ')
        if state is None:
            tokens = self._tokenizer.encode(cleaned, add_bos=True) + self._tokenizer.encode('\n')
        else:
            discrete = np.digitize(state, bins=np.linspace(-1, 1, 257)[:-1]) - 1
            full = f'Task: {cleaned}, State: ' + ' '.join(map(str, discrete)) + ';\nAction: '
            tokens = self._tokenizer.encode(full, add_bos=True)
        if len(tokens) > self._max_len:
            raise ValueError('pi05 prompt would be truncated; this contract supports at most 256 tokens')
        return original_tokenize(self, prompt, state)

    PaligemmaTokenizer.tokenize = tokenize


def strict_weight_loader():
    import flax.traverse_util as flatten
    import numpy as np
    from openpi.models import model

    class Loader:
        def load(self, reference):
            actual = flatten.flatten_dict(model.restore_params('/weights', restore_type=np.ndarray), sep='/')
            expected = flatten.flatten_dict(reference, sep='/')
            if actual.keys() != expected.keys():
                raise ValueError('pi05 base has unexpected missing or extra parameters')
            result, resized = {}, []
            for key, value in actual.items():
                if tuple(value.shape) != tuple(expected[key].shape):
                    if not any(p in key.split('/') for p in ('action_in_proj', 'action_out_proj')):
                        raise ValueError('Unexpected pi05 base shape: ' + key)
                    result[key] = expected[key]
                    resized.append(key)
                else:
                    result[key] = value.astype(expected[key].dtype)
            if len(resized) != 3:
                raise ValueError('Expected pi05_base with exactly three action projections expanded to 80D')
            write('/output/weight-loading.json', {'reinitialized_action_projections': resized,
                  'matched_parameters': len(actual) - len(resized)})
            return flatten.unflatten_dict(result, sep='/')
    return Loader()


def schedule_parameters(config):
    """Keep a positive cosine phase, including one-update diagnostic runs.

Optax's warmup_cosine_decay_schedule constructs its cosine schedule eagerly
and rejects decay_steps <= warmup_steps, even if no decay step will be reached.
"""
    return dict(warmup_steps=min(1000, max(0, config['steps'] - 1)),
                peak_lr=config['learning_rate'], decay_steps=config['steps'],
                decay_lr=config['learning_rate'])


def make_config(config):
    from openpi.training import config as native
    template = native.get_config('pi05_office_o01_o10_50hz')
    data = dataclasses.replace(template.data, repo_id='train',
        assets=native.AssetsConfig(assets_dir='/output/assets', asset_id='train'))
    schedule = dataclasses.replace(template.lr_schedule, **schedule_parameters(config))
    return dataclasses.replace(template, name='humanoiddojo_native', exp_name='train',
        seed=config['seed'], checkpoint_base_dir='/output/checkpoints', assets_base_dir='/output/assets',
        data=data, model=dataclasses.replace(template.model, max_token_len=256,
            action_dim=80, action_horizon=config['action_horizon']),
        weight_loader=strict_weight_loader(), lr_schedule=schedule,
        num_train_steps=config['steps'], save_interval=config['checkpoint_every'],
        keep_period=config['checkpoint_every'], batch_size=config['global_batch'],
        fsdp_devices=config['world_size'], num_workers=0,
        wandb_enabled=False, resume=False, overwrite=False, log_interval=10)


def train(config, native_config, source):
    import jax
    import numpy as np
    from openpi.training import checkpoints, data_loader, sharding
    if jax.process_count() != 1 or jax.device_count() != config['world_size']:
        raise ValueError('Visible JAX device count differs from the explicit launch configuration')
    if any(device.platform != 'gpu' for device in jax.devices()):
        raise ValueError('pi05 training requires CUDA JAX devices')
    native = load_module('humanoiddojo_pi05_native_train', source / 'scripts/train.py')
    rng = jax.random.key(native_config.seed)
    train_rng, init_rng = jax.random.split(rng)
    mesh = sharding.make_mesh(config['world_size'])
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    loader = data_loader.create_data_loader(native_config, sharding=data_sharding, shuffle=True)
    iterator = iter(loader)
    batch = next(iterator)
    state, state_sharding = native.init_train_state(native_config, init_rng, mesh, resume=False)
    jax.block_until_ready(state)
    probes = [(str(path), leaf) for path, leaf in jax.tree_util.tree_flatten_with_path(state.params)[0]
              if 'action_out_proj' in str(path) and hasattr(leaf, 'dtype')]
    if not probes:
        raise RuntimeError('No action output projection found for the update audit')
    probe_path, probe_leaf = probes[0]
    before = np.asarray(jax.device_get(probe_leaf)).reshape(-1)[:4096].astype(np.float32).copy()
    step_fn = jax.jit(functools.partial(native.train_step, native_config),
        in_shardings=(replicated, state_sharding, data_sharding),
        out_shardings=(state_sharding, replicated), donate_argnums=(1,))
    manager, resuming = checkpoints.initialize_checkpoint_dir(native_config.checkpoint_dir,
        keep_period=native_config.keep_period, overwrite=False, resume=False)
    if resuming:
        raise ValueError('Implicit pi05 resume is disabled')
    try:
        for index in range(config['steps']):
            with sharding.set_mesh(mesh):
                state, metrics = step_fn(train_rng, state, batch)
            completed = index + 1
            if completed == config['steps']:
                leaf = next(leaf for path, leaf in jax.tree_util.tree_flatten_with_path(state.params)[0]
                            if str(path) == probe_path)
                after = np.asarray(jax.device_get(leaf)).reshape(-1)[:4096].astype(np.float32)
                delta = float(np.max(np.abs(after - before)))
                if not np.isfinite(delta) or delta <= 0:
                    raise RuntimeError('The sampled pi05 action projection did not change')
                write('/output/optimizer-audit.json', {'parameter_path': probe_path,
                    'parameter_max_delta': delta, 'any_parameter_changed': True,
                    'optimizer_updates': completed})
            if completed % native_config.log_interval == 0 or completed == config['steps']:
                values = {key: float(value) for key, value in jax.device_get(metrics).items()}
                if not all(np.isfinite(value) for value in values.values()):
                    raise FloatingPointError('Nonfinite pi05 training metrics')
                print('TRAIN_PROGRESS', {'step': completed, **values}, flush=True)
            if completed % config['checkpoint_every'] == 0 or completed == config['steps']:
                jax.block_until_ready(state)
                if int(state.step) != completed:
                    raise RuntimeError('Native pi05 optimizer count differs')
                checkpoints.save_state(manager, state, loader, completed)
            if completed < config['steps']:
                batch = next(iterator)
        manager.wait_until_finished()
    finally:
        manager.close()
    checkpoint = Path(native_config.checkpoint_dir) / str(config['steps'])
    if not all((checkpoint / key).is_dir() for key in ('params', 'train_state', 'assets')):
        raise RuntimeError('Incomplete final native pi05 checkpoint')
    write('/output/training.json', {'status': 'completed', 'model': 'pi05',
        'completed_optimizer_steps': int(state.step), 'checkpoint': str(checkpoint),
        'optimizer_and_ema_saved': True, 'resume_supported': False, 'evaluation_performed': False})


def main():
    config = load_config('pi05')
    environment()
    logging.basicConfig(level=logging.INFO)
    os.environ.update(HF_LEROBOT_HOME='/output/datasets', OPENPI_DATA_HOME='/output/openpi-cache',
        DOJO_TOKENIZER='/tokenizer/paligemma_tokenizer.model', WANDB_MODE='disabled',
        JAX_PLATFORMS='cuda', XLA_PYTHON_CLIENT_PREALLOCATE='false',
        JAX_COMPILATION_CACHE_DIR='/output/jax-cache')
    report = preflight()
    require_full_batch(report, config)
    write('/output/input-contract.json', report)
    for path in ('/output/datasets', '/output/assets/train'):
        Path(path).mkdir(parents=True, exist_ok=False)
    Path('/output/datasets/train').symlink_to('/data', target_is_directory=True)
    shutil.copyfile('/binding/norm_stats.json', '/output/assets/train/norm_stats.json')
    source, lerobot = source_roots()
    activate(source, lerobot)
    native = make_config(config)
    write('/output/pi05-native-config.json', read_config(native))
    train(config, native, source)


def read_config(config):
    import json
    return json.loads(json.dumps(dataclasses.asdict(config), default=str))


if __name__ == '__main__':
    main()
