"""Psi0 action-header fine-tuning with explicit portable resource bindings."""
from pathlib import Path
import inspect
import math
import os
import runpy
import sys
import textwrap

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core_support import (environment, fresh_run, load_config, native_view,
                          load_module, read, require_file, require_full_batch, torchrun, write)

REPO = Path(__file__).resolve().parents[3]


def preflight(data='/data', source='/source', weights='/weights', clip='/clip'):
    info = native_view(data, fps=30, columns={'states': 43, 'action': 78})
    if 'observation.images.egocentric' not in info['features']:
        raise ValueError('Psi0 requires observation.images.egocentric')
    stats = read(require_file(Path(data) / 'meta/stats_psi0.json'))
    for field, width in [('states', 43), ('action', 78)]:
        for key in ('mean', 'std', 'min', 'max', 'q01', 'q99'):
            values = stats.get(field, {}).get(key, [])
            if len(values) != width or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
                raise ValueError(f'Invalid Psi0 statistics: {field}.{key}')
    require_file(Path(source) / 'src/psi/config/train/finetune_sonic_psi0_config.py')
    require_file(Path(source) / 'src/psi/trainers/finetune.py')
    for name in ('config.json', 'model.safetensors', 'action_header.safetensors',
                 'tokenizer_config.json', 'tokenizer.json', 'vocab.json', 'merges.txt',
                 'preprocessor_config.json', 'video_preprocessor_config.json'):
        require_file(Path(weights) / name)
    for name in ('config.json', 'model.safetensors', 'tokenizer_config.json', 'vocab.json', 'merges.txt'):
        require_file(Path(clip) / name)
    # Reuse the stdlib-only structural check from the accepted portable entry:
    # complete safetensors payloads, Qwen3-VL/CLIP identity, 80D/horizon30 head.
    validator = load_module('humanoiddojo_psi0_weight_contract', REPO / 'portable/psi0/train_entry.py')
    validator.inspect_weights(weights, clip)
    return {'episodes': info['total_episodes'], 'frames': info['total_frames'], 'fps': 30,
            'state_dim': 43, 'action_dim': 78, 'padded_state_dim': 45,
            'padded_action_dim': 80, 'action_horizon': 30,
            'sampling': 'uniform_over_frames', 'held_out_validation': False}


def build_arguments(c):
    """Build native Tyro arguments without importing Torch or the model."""
    values = {
        'seed': c['seed'], 'exp': 'humanoiddojo_psi0_native',
        'train.name': 'finetune', 'train.num-workers': 4,
        'train.output_dir': '/output/run', 'train.data_parallel': 'ddp',
        'train.mixed_precision': 'bf16', 'train.train_batch_size': c['per_device_batch'],
        'train.gradient_accumulation_steps': c['gradient_accumulation_steps'],
        'train.learning_rate': c['learning_rate'], 'train.max_training_steps': c['steps'],
        'train.warmup_ratio': 'None', 'train.warmup_steps': min(1000, c['steps']),
        'train.checkpointing_steps': c['checkpoint_every'],
        'train.preserve_checkpoint_every': c['checkpoint_every'],
        'train.max_checkpoints_to_keep': max(1, (c['steps'] + c['checkpoint_every'] - 1) // c['checkpoint_every']),
        'train.validation_steps': 0, 'train.max_grad_norm': 1.0,
        'train.lr_scheduler_type': 'cosine', 'train.lr_scheduler_kwargs.weight_decay': 1e-6,
        'log.report_to': 'None', 'wandb.resume': 'never', 'data.root_dir': str(Path('/data').parent),
        'data.transform.repack.dataset-name': 'sonic',
        'data.transform.repack.pad-action-dim': 80, 'data.transform.repack.pad-state-dim': 45,
        'data.transform.repack.instruction-key': 'task',
        'data.transform.repack.action-chunk-size': c['action_horizon'],
        'data.transform.repack.state-temporal-jitter': 0,
        'data.transform.repack.state-temporal-jitter-prob': 0.0,
        'data.transform.field.stat-path': '/data/meta/stats_psi0.json',
        'data.transform.field.state-noise-std': 0.0,
        'data.transform.field.action_norm_type': 'bounds',
        'data.transform.field.pad-action-dim': 80, 'data.transform.field.pad-state-dim': 45,
        'data.transform.model.gaussian-noise.mean': 0,
        'data.transform.model.gaussian-noise.std': 3,
        'data.transform.model.gaussian-noise.prob-skip': 0.1,
        'model.model_name_or_path': '/weights', 'model.pretrained-action-header-path': '/weights',
        'model.noise-scheduler': 'flow', 'model.train-diffusion-steps': 1000,
        'model.eval-diffusion-steps': 8, 'model.n_conditions': 0, 'model.n_cams': 1,
        'model.action-chunk-size': c['action_horizon'], 'model.action-dim': 80,
        'model.action-exec-horizon': c['action_horizon'], 'model.observation-horizon': 1,
        'model.odim': 45, 'model.dropout': 0.0, 'model.state-feature-dropout': 0.0,
        'model.view_feature_dim': 2048, 'model.lang-backbone-lr': 1e-6,
        'model.vision-tower-lr': 1e-5, 'model.mm-projector-lr': 1e-4,
        'model.qk-norm': 'rms_norm', 'model.num-blocks': 12, 'model.state-drop-prob': 0.0,
        'model.pooled-text-encoder': 'clip', 'model.pooled-text-encoder-path': '/clip',
        'model.pooled-projection-dim': 768, 'model.pooled-cache-path': '/output/run/clip_pooled_cache.pt',
        'model.max-delay': 8,
    }
    args = ['finetune_sonic_psi0_config', *[f'--{key}={value}' for key, value in values.items()]]
    sequences = {
        'train.lr_scheduler_kwargs.betas': ['0.95', '0.999'],
        'data.train_repo_ids': [Path('/data').name], 'data.val_repo_ids': [Path('/data').name],
        'data.transform.repack.action-keys': ['action'], 'data.transform.repack.state-keys': ['states'],
        'data.transform.repack.image-keys': ['observation.images.egocentric'],
        'data.transform.field.stat-action-keys': ['action'], 'data.transform.field.stat-state-keys': ['states'],
        'data.transform.model.resize.size': ['240', '320'],
        'data.transform.model.center_crop.size': ['240', '320'],
        'model.vlm-layer-indices': list(map(str, [3, 5, 8, 10, 12, 14, 17, 19, 21, 23, 26, 28])),
    }
    for key, values in sequences.items():
        args += ['--' + key, *values]
    args += ['--' + key for key in (
        'no-auto-tag-run', 'data.transform.field.no-use-norm-mask',
        'data.transform.field.normalize-state', 'data.transform.model.img-aug',
        'data.transform.model.no-view-aug', 'model.no-tune-vlm', 'model.no-tune-mm-llm',
        'model.no-tune-mm-vision', 'model.no-tune-mm-mlp', 'model.no-gradient-checkpointing',
        'model.no-use_film', 'model.combined-temb', 'model.state-as-action-token',
        'model.state-null-token', 'model.no-rtc')]
    return args


def install_training_hooks(config):
    from psi.trainers.trainer import Trainer
    from psi.trainers.finetune import FinetuneTrainer
    import psi.config.transform as transforms

    original_init = FinetuneTrainer.init_models
    original_train = FinetuneTrainer.set_train
    original_save = Trainer.save_checkpoint

    def init_models(self):
        original_init(self)
        trainable = [(name, p) for name, p in self.model.named_parameters() if p.requires_grad]
        if not trainable or any(not name.startswith('action_header.') for name, _ in trainable):
            raise ValueError('Psi0 requires action_header-only training')
        if self.global_train_batch_size != config['global_batch']:
            raise ValueError('Parsed Psi0 global batch differs from launch configuration')

    def set_train(self):
        original_train(self)
        self.unwrap_model().vlm_model.eval()

    def save_checkpoint(self, step):
        checkpoint = original_save(self, step)
        if self.accelerator.is_main_process:
            write(Path(checkpoint) / 'progress.json', {'global_step': step, 'target_steps': config['steps']})
        self.accelerator.wait_for_everyone()
        return checkpoint

    def should_skip_step(self, grad_norm):
        if grad_norm is not None and not math.isfinite(float(grad_norm)):
            raise FloatingPointError('Nonfinite Psi0 gradient before optimizer update')
        return False

    Trainer.project_dir = property(lambda self: '/output/run')
    Trainer.save_checkpoint = save_checkpoint
    FinetuneTrainer.init_models = init_models
    FinetuneTrainer.set_train = set_train
    FinetuneTrainer.should_skip_step = should_skip_step
    # Preserve the archived training augmentation after color jitter. This is
    # applied in the main process before the native fork-based data loaders.
    source = textwrap.dedent(inspect.getsource(transforms.Psi0ModelTransform.__call__))
    needle = 'self.color_jitter() if do_img_aug else v2.Identity(),'
    addition = 'self.gaussian_noise if do_img_aug else v2.Identity(),'
    if addition not in source:
        if source.count(needle) != 1:
            raise ValueError('Unsupported Psi0 image-transform source version')
        source = source.replace(needle, needle + '\n        ' + addition)
        namespace = {}
        exec(compile(source, '<humanoiddojo_psi0_training_augmentation>', 'exec'), transforms.__dict__, namespace)
        transforms.Psi0ModelTransform.__call__ = namespace['__call__']


def main():
    config = load_config('Psi0')
    environment()
    os.environ.update(WANDB_MODE='offline', WANDB_RESUME='never', PSI_HOME='/source')
    # The archived entry logs these names. Credentials are not training inputs.
    for name in ('HF_TOKEN', 'WANDB_API_KEY'):
        os.environ.pop(name, None)
    if '--rank-worker' not in sys.argv:
        report = preflight()
        require_full_batch(report, config)
        write('/output/input-contract.json', report)
        write('/output/native-arguments.json', build_arguments(config))
        fresh_run()
        torchrun(Path(__file__).resolve(), config['world_size'])
        checkpoint = Path('/output/run/checkpoints') / f'ckpt_{config["steps"]}'
        if read(require_file(checkpoint / 'progress.json')).get('global_step') != config['steps']:
            raise RuntimeError('Final Psi0 optimizer step was not confirmed')
        write('/output/training.json', {'status': 'completed', 'model': 'Psi0',
              'completed_optimizer_steps': config['steps'], 'checkpoint': str(checkpoint),
              'trainable_scope': 'action_header', 'resume_supported': False,
              'evaluation_performed': False})
        return
    sys.path[:0] = ['/source/src', '/source', '/source/scripts']
    import psi
    if not Path(psi.__file__).resolve().is_relative_to('/source'):
        raise RuntimeError('Psi0 imported outside the explicit source mount')
    install_training_hooks(config)
    entry = REPO / 'benchmark/sources/training/apartment_v3_7models_20261130/train_entry.py'
    sys.argv = [str(entry), *build_arguments(config)]
    runpy.run_path(str(entry), run_name='__main__')


if __name__ == '__main__':
    main()
