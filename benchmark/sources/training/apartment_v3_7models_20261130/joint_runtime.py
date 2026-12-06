"""Run-specific invariants and augmentation/checkpoint policy for joint training."""
from pathlib import Path
import inspect
import json
import math
import os
import textwrap
from runtime_settings import benchmark_only,global_batch,training_steps
from common import plan

_APPLIED = False


def checkpoint_policy(completed_step, checkpointing_steps, max_training_steps):
    if min(completed_step, checkpointing_steps, max_training_steps) <= 0:
        raise ValueError('Checkpoint steps must be positive')
    if benchmark_only():
        assert max_training_steps==checkpointing_steps==50
        return False
    assert checkpointing_steps == max_training_steps == 40000
    interval = 40000
    return completed_step % interval == 0 or completed_step == max_training_steps


def initialize_worker(worker_id):
    # runpy may make scripts/train.py the spawn entry point: initialize explicitly.
    apply()
    from psi.config.transform import Psi0ModelTransform
    from psi.trainers.trainer import worker_init_fn
    assert Psi0ModelTransform.__call__.__code__.co_filename == '<office_O1_8gpu_30hz_color_and_gaussian_noise>'
    worker_init_fn(worker_id)


def apply():
    global _APPLIED
    if _APPLIED:
        return
    import psi.config.transform as transforms
    import psi.trainers.trainer as trainer_module
    from psi.trainers.finetune import FinetuneTrainer
    import psi.trainers.finetune as finetune_module
    recipe = plan()['models']['Psi0']
    prefetch = int(recipe.get('prefetch_factor', 2))
    if prefetch < 1:
        raise ValueError('Psi0 prefetch_factor must be positive')
    if recipe.get('qwen_grid_cache', True) and os.environ.get('GUOBENCH_DISABLE_TRAIN_OPT') != '1':
        from qwen_grid_cache import install as install_grid_cache
        install_grid_cache()

    # Keep the augmentation inside the existing no_aug gate, after color jitter.
    source = textwrap.dedent(inspect.getsource(transforms.Psi0ModelTransform.__call__))
    needle = 'self.color_jitter() if do_img_aug else v2.Identity(),'
    assert source.count(needle) == 1
    source = source.replace(needle, needle+'\n        self.gaussian_noise if do_img_aug else v2.Identity(),')
    namespace = {}
    exec(compile(source, '<office_O1_8gpu_30hz_color_and_gaussian_noise>', 'exec'), transforms.__dict__, namespace)
    transforms.Psi0ModelTransform.__call__ = namespace['__call__']
    trainer_module.should_save_training_checkpoint = checkpoint_policy

    loader_source = textwrap.dedent(inspect.getsource(FinetuneTrainer.create_dataloaders))
    assert 'else 12' in loader_source and 'else 4' in loader_source
    loader_source = loader_source.replace('else 12', 'else self.train_cfg.num_workers').replace('else 4', f'else {prefetch}')
    loader_namespace = {}
    exec(compile(loader_source, '<office_O1_8gpu_30hz_dataloader_workers>', 'exec'), finetune_module.__dict__, loader_namespace)
    FinetuneTrainer.create_dataloaders = loader_namespace['create_dataloaders']
    finetune_module.worker_init_fn = initialize_worker

    original_init = FinetuneTrainer.init_models
    original_optimizer = FinetuneTrainer.create_optimizers
    original_set_train = FinetuneTrainer.set_train

    def init_models(self):
        original_init(self)
        assert not self.vlm_trainable_components(), 'This run freezes every VLM component'
        assert all(not p.requires_grad for p in self.model.vlm_model.parameters())
        trainable = [(name, p) for name, p in self.model.named_parameters() if p.requires_grad]
        assert trainable and all(name.startswith('action_header.') for name, _ in trainable)
        assert self.global_train_batch_size == global_batch(128) and self.world_size == 8
        assert self.gradient_accumulation_steps == 1
        assert self.model_cfg.action_chunk_size == self.model_cfg.action_exec_horizon == 30
        assert self.model_cfg.eval_diffusion_steps == 8
        self._joint_model_audit = dict(
            vlm_trainable_parameters=0, trainable_scope='action_header',
            trainable_parameters=sum(p.numel() for _, p in trainable),
            frozen_parameters=sum(p.numel() for p in self.model.parameters() if not p.requires_grad),
            global_batch=self.global_train_batch_size, batch_per_gpu=self.global_train_batch_size//8, world_size=8, gradient_accumulation=1,
            dataloader_workers_per_rank=self.train_cfg.num_workers, prefetch_factor=prefetch,
            max_optimizer_updates=training_steps(), warmup_optimizer_updates=1000,
            action_horizon=30, inference_flow_steps=8,
            checkpoint_steps=[] if benchmark_only() else [40000],benchmark_only=benchmark_only(),
            training_image_augmentation='color jitter plus Gaussian noise; validation clean',
        )
        print('JOINT_MODEL_AUDIT', json.dumps(self._joint_model_audit), flush=True)

    def create_optimizers(self):
        optimizer = original_optimizer(self)
        import torch
        assert isinstance(optimizer, torch.optim.AdamW)
        assert len(optimizer.state) == 0, 'Fresh optimizer required'
        assert len(optimizer.param_groups) == 1
        assert optimizer.param_groups[0]['group_name'] == 'action_header'
        assert optimizer.param_groups[0]['lr'] == 1e-4
        if self.accelerator.is_main_process:
            path = Path(self.project_dir)
            path.mkdir(parents=True, exist_ok=True)
            audit = dict(self._joint_model_audit, optimizer='AdamW', learning_rate=1e-4,
                         betas=list(optimizer.defaults['betas']), weight_decay=optimizer.defaults['weight_decay'])
            (path/'joint_training_audit.json').write_text(json.dumps(audit, indent=2)+'\n')
        return optimizer

    def set_train(self):
        original_set_train(self)
        self.unwrap_model().vlm_model.eval()

    def should_skip_step(self, grad_norm):
        # The task's step counter must represent optimizer updates, not skipped batches.
        if grad_norm is not None and not math.isfinite(float(grad_norm)):
            raise FloatingPointError(f'Nonfinite action expert gradient at update {self.global_step}; stopping before counting it')
        return False

    FinetuneTrainer.init_models = init_models
    FinetuneTrainer.create_optimizers = create_optimizers
    FinetuneTrainer.set_train = set_train
    FinetuneTrainer.should_skip_step = should_skip_step

    _APPLIED = True
