"""Full XR-1 Stage3 training on an explicit native SONIC view.

The training loop and dataset reader are the repository's archived XR-1
implementation. Only filesystem bindings, requested hyperparameters, and local
tokenizer loading are adapted here; the H01-named reader accepts any number of
episodes and tasks with its documented 46-state/78-action semantic layout.
"""
from pathlib import Path
import os
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core_support import (environment, exact_replace, fresh_run, load_config,
                          native_view, read, require_file, require_full_batch, torchrun, write)

REPO = Path(__file__).resolve().parents[3]


def source_package(source):
    source = Path(source)
    for root in (source, source / 'source'):
        if (root / 'lerobot/common/policies/xr1/modeling_xr1_stage2.py').is_file():
            return root / 'lerobot'
    raise ValueError('/source must contain lerobot/ or source/lerobot/ with XR-1 Stage2')


def validate_modality(info, modality):
    """Accept joint43 + separate gravity3, or a packed state46, without overlap."""
    features = info.get('features', {})
    state_spec = features.get('observation.state', {})
    if state_spec.get('shape') not in ([43], [46]):
        raise ValueError('XR1 needs observation.state43 + gravity3, or packed observation.state46')
    state_width = state_spec['shape'][0]
    names = state_spec.get('names')
    if not isinstance(names, list) or len(names) != state_width or any(not isinstance(n, str) for n in names):
        raise ValueError('XR1 observation.state needs one name per channel')
    state = ['left_leg', 'right_leg', 'waist', 'left_arm', 'right_arm',
             'left_hand', 'right_hand', 'projected_gravity']
    action = ['motion_token', 'left_hand_joints', 'right_hand_joints']
    occupied = {}
    joint_names = []
    for key, widths in [('state', dict(zip(state, [6, 6, 3, 7, 7, 7, 7, 3]))),
                        ('action', dict(zip(action, [64, 7, 7])))]:
        for name, width in widths.items():
            spec = modality.get(key, {}).get(name, {})
            start, end = spec.get('start'), spec.get('end')
            if any(isinstance(v, bool) or not isinstance(v, int) for v in (start, end)) or end - start != width:
                raise ValueError(f'Unsupported SONIC modality: {key}.{name}')
            field = spec.get('original_key', 'observation.state' if key == 'state' else None)
            shape = features.get(field, {}).get('shape', [])
            if len(shape) != 1 or not isinstance(shape[0], int) or not 0 <= start < end <= shape[0]:
                raise ValueError(f'Out-of-bounds modality: {key}.{name}')
            selected = set(range(start, end))
            if occupied.setdefault(field, set()) & selected:
                raise ValueError(f'Overlapping modality ranges: {key}.{name}')
            occupied[field].update(selected)
            if key == 'state' and name != 'projected_gravity':
                if field != 'observation.state':
                    raise ValueError('The native XR1 reader requires joints in observation.state')
                joint_names.extend(names[start:end])
            if name == 'projected_gravity':
                if state_width == 43 and (field == 'observation.state' or shape != [3]):
                    raise ValueError('state43 requires an explicitly named separate gravity3 feature')
                if state_width == 46 and field != 'observation.state':
                    raise ValueError('Packed state46 must contain its gravity channels')
    if len(joint_names) != 43 or len(set(joint_names)) != 43:
        raise ValueError('The 43 XR1 joint names must be complete and unique')
    if occupied['observation.state'] != set(range(state_width)):
        raise ValueError('XR1 state modality must cover every source state channel')
    return state_width


def preflight(data='/data', source='/source', tokenizer='/tokenizer', weights='/weights'):
    info = native_view(data, fps=50, columns={'action': 78})
    modality = read(require_file(Path(data) / 'meta/modality.json'))
    source_state_dim = validate_modality(info, modality)
    source_package(source)
    for name in ('config.json', 'tokenizer.model'):
        require_file(Path(tokenizer) / name)
    require_file(Path(weights) / 'model.safetensors')
    return {'episodes': info['total_episodes'], 'frames': info['total_frames'],
            'fps': 50, 'state_dim': 46, 'source_state_dim': source_state_dim,
            'action_dim': 78, 'action_horizon': 30,
            'sampling': 'uniform_over_frames', 'resume_supported': False}


def prepare_overlay(config, source='/source', output='/output/overlay', repo=REPO):
    output = Path(output)
    if output.exists():
        raise FileExistsError('Fresh source overlay required')
    shutil.copytree(source_package(source).parent, output / 'source',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.git'))
    original = Path(repo) / 'benchmark/sources/models/XR-1'
    for name in ('h01_data.py', 'h01_training.py'):
        shutil.copyfile(original / name, output / name)
    cfg_path = output / 'source/lerobot/common/policies/xr1/configuration_xr1_stage2.py'
    model_path = output / 'source/lerobot/common/policies/xr1/modeling_xr1_stage2.py'
    if '    tokenizer_path: str | None = None' not in cfg_path.read_text():
        exact_replace(cfg_path, '    tokenizer_max_length: int = 48',
                      '    tokenizer_path: str | None = None\n    tokenizer_max_length: int = 48')
    if 'local_files_only=True' not in model_path.read_text().split('self.language_tokenizer', 1)[-1].split('\n\n', 1)[0]:
        exact_replace(model_path,
            '        if self.config.real_robot_dev:\n'
            '            self.language_tokenizer = AutoTokenizer.from_pretrained(f"{REAL_ROBOT_DEPLOY_ROOT_PATH}/PretrainModel/paligemma-3b-pt-224")\n'
            '        else:\n'
            '            self.language_tokenizer = AutoTokenizer.from_pretrained("../pretrained/paligemma-3b-pt-224")',
            '        if not config.tokenizer_path or not Path(config.tokenizer_path).is_absolute():\n'
            '            raise ValueError("Explicit absolute tokenizer_path is required")\n'
            '        self.language_tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_path, local_files_only=True)')
    trainer = output / 'h01_training.py'
    for old, new in [
        ('        stage1_supervised=False,', '        stage1_supervised=False,\n        tokenizer_path=str(TOKENIZER),'),
        ('        n_action_steps=50,', f'        n_action_steps={config["action_horizon"]},'),
        ('        action_chunk_size=50,', f'        action_chunk_size={config["action_horizon"]},'),
        ('    set_seed(42)', '    set_seed(config["seed"])'),
        ('    dataset = H01Dataset(tuple(source["dataset_path"] for source in sources))',
         '    dataset = H01Dataset(tuple(source["dataset_path"] for source in sources), horizon=config["action_horizon"])'),
        ('num_workers=config.get("data_workers", 2), pin_memory=True, persistent_workers=True',
         'num_workers=config.get("data_workers", 2), pin_memory=True, persistent_workers=config.get("data_workers", 2) > 0'),
        ('            if not acc.sync_gradients:\n                continue',
         '            if not acc.sync_gradients or acc.optimizer_step_was_skipped:\n                continue'),
    ]:
        exact_replace(trainer, old, new)
    write(output / 'adaptation.json', {'source': str(source), 'horizon': config['action_horizon'],
          'seed': config['seed'], 'base_loop': 'benchmark/sources/models/XR-1/h01_training.py',
          'fixed_task_or_episode_count': False})
    return output


def rank_worker(config):
    overlay = Path('/output/overlay')
    sys.path[:0] = [str(overlay), str(overlay / 'source')]
    import h01_training
    import lerobot
    if not Path(lerobot.__file__).resolve().is_relative_to(overlay):
        raise RuntimeError('XR-1 imported outside the explicit source overlay')
    h01_training.TOKENIZER = Path('/tokenizer')
    worker_config = read('/output/xr1-worker-config.json')
    h01_training.train(worker_config)


def main():
    config = load_config('XR1')
    environment()
    if '--rank-worker' in sys.argv:
        rank_worker(config)
        return
    report = preflight()
    require_full_batch(report, config)
    write('/output/input-contract.json', report)
    prepare_overlay(config)
    run = fresh_run()
    worker = dict(gpus=list(range(config['world_size'])), steps=config['steps'],
                  smoke_steps=0, save_steps=config['checkpoint_every'],
                  per_gpu_batch_size=config['per_device_batch'],
                  gradient_accumulation_steps=config['gradient_accumulation_steps'],
                  effective_batch_size=config['global_batch'], seed=config['seed'],
                  action_horizon=config['action_horizon'], data_workers=2,
                  learning_rate=config['learning_rate'], resume_checkpoint=None,
                  initial_checkpoint='/weights', output_dir=str(run),
                  data={'dataset_path': '/data'})
    write('/output/xr1-worker-config.json', worker)
    torchrun(Path(__file__).resolve(), config['world_size'])
    checkpoint = run / f'checkpoint-{config["steps"]}'
    progress = read(require_file(checkpoint / 'progress.json'))
    if progress.get('global_step') != config['steps']:
        raise RuntimeError('Final XR-1 optimizer step was not confirmed')
    require_file(checkpoint / 'pretrained_model/model.safetensors')
    write('/output/training.json', {'status': 'completed', 'model': 'XR1',
          'completed_optimizer_steps': config['steps'], 'checkpoint': str(checkpoint),
          'resume_supported': False, 'evaluation_performed': False})


if __name__ == '__main__':
    main()
