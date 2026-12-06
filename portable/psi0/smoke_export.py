"""Opt-in diagnostic export. Frozen 40,000-step training sources stay unchanged."""
import hashlib
import json
import os
from pathlib import Path
import shutil


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def checkpoint_policy(completed, interval, maximum):
    if interval != 50 or maximum != 50 or not 1 <= completed <= 50:
        raise ValueError('Diagnostic export is restricted to 50 updates')
    return completed == 50


def export_state(state, destination, metadata, bindings):
    """Atomic, self-contained export; verify every tensor after serialization."""
    import torch
    from safetensors.torch import save_file
    from safetensors import safe_open
    if metadata.get('global_step') != 50 or metadata.get('max_training_steps') != 50:
        raise ValueError('Only a completed 50-update smoke run may be exported')
    destination = Path(destination)
    partial = destination.with_name('.' + destination.name + '.partial')
    if destination.exists() or partial.exists():
        raise FileExistsError('Refusing to replace checkpoint or partial export')
    if not state or not any(k.startswith('action_header.') for k in state) or not any(k.startswith('vlm_model.') for k in state):
        raise ValueError('Expected the full VLM and action header state')
    if any(not k.startswith(('action_header.', 'vlm_model.')) for k in state):
        raise ValueError('Unexpected model namespace')
    tensors = {}
    for name, value in state.items():
        if not torch.isfinite(value).all():
            raise ValueError('Nonfinite model tensor: ' + name)
        # Separate tied storage explicitly; reloading requires every key, strictly.
        tensors[name] = value.detach().cpu().contiguous().clone()
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial.mkdir()
    save_file(tensors, str(partial/'model.safetensors'))
    with safe_open(str(partial/'model.safetensors'), framework='pt', device='cpu') as saved:
        if set(saved.keys()) != set(tensors):
            raise ValueError('Exported tensor keys differ')
        for name, value in tensors.items():
            other = saved.get_tensor(name)
            if value.dtype != other.dtype or not torch.equal(value, other):
                raise ValueError('Export round-trip differs: ' + name)
    for name, source in bindings.items():
        if Path(name).name != name or name in {'model.safetensors', 'integrity.json'}:
            raise ValueError('Invalid binding filename')
        shutil.copyfile(source, partial/name)
    record = dict(schema_version=1, kind='diagnostic-smoke-not-formal-baseline',
                  global_step=50, max_training_steps=50, resume_state_saved=False,
                  tensor_roundtrip='exact', tensor_count=len(tensors), metadata=metadata,
                  files={p.name: dict(bytes=p.stat().st_size, sha256=sha256(p))
                         for p in sorted(partial.iterdir())})
    (partial/'integrity.json').write_text(json.dumps(record, indent=2)+'\n')
    partial.rename(destination)
    return record


def verify_export(root):
    root = Path(root).resolve(strict=True)
    manifest = root/'integrity.json'
    if manifest.is_symlink():
        raise ValueError('Symlink manifest forbidden')
    info = json.loads(manifest.read_text())
    if info['kind'] != 'diagnostic-smoke-not-formal-baseline' or info['global_step'] != 50:
        raise ValueError('Expected an explicitly marked smoke checkpoint')
    if {p.name for p in root.iterdir()} != set(info['files']) | {'integrity.json'}:
        raise ValueError('Checkpoint file set differs')
    for name, expected in info['files'].items():
        p = root/name
        if Path(name).name != name or p.is_symlink() or not p.is_file():
            raise ValueError('Invalid checkpoint file')
        if p.stat().st_size != expected['bytes'] or sha256(p) != expected['sha256']:
            raise ValueError('Checkpoint checksum mismatch: ' + name)
    return info


def save_checkpoint(self, global_step):
    import torch.distributed as dist
    if not checkpoint_policy(global_step, 50, self.max_training_steps):
        raise ValueError('Premature export')
    accelerator = self.accelerator
    accelerator.wait_for_everyone()
    state = accelerator.get_state_dict(self.model)
    result = [None]
    destination = Path(self.project_dir)/'checkpoints/ckpt_50'
    if accelerator.is_main_process:
        try:
            here = Path(__file__).parent
            audit_path = Path(self.project_dir)/'joint_training_audit.json'
            audit = json.loads(audit_path.read_text())
            audit.update(checkpoint_steps=[50], checkpoint_kind='diagnostic-smoke-not-formal-baseline')
            audit_path.write_text(json.dumps(audit, indent=2)+'\n')
            export_state(state, destination,
                         dict(global_step=global_step, max_training_steps=self.max_training_steps,
                              foundation_manifest_sha256=sha256(here/'weights/manifest.json'),
                              source_lock_sha256=sha256(here/'source-lock.json')),
                         {'run_config.json': Path(self.project_dir)/'run_config.json',
                          'joint_training_audit.json': audit_path,
                          'stats_psi0.json': Path('/data/meta/stats_psi0.json'),
                          'conversion.json': Path('/data/meta/conversion.json'),
                          'contract.json': here/'contract.json',
                          'execution.json': Path('/output/execution.json'),
                          'weight-verification.json': Path('/output/weight-verification.json'),
                          'foundation-manifest.json': here/'weights/manifest.json',
                          'training-plan.json': Path('/output/training-plan.json')})
        except Exception as error:
            result[0] = f'{type(error).__name__}: {error}'
    if dist.is_initialized():
        dist.broadcast_object_list(result, src=0)
    if result[0]:
        raise RuntimeError(result[0])
    accelerator.wait_for_everyone()
    return str(destination)


def install():
    if os.environ.get('DOJO_EXPORT_SMOKE') != '1' or os.environ.get('TRAIN_STEPS') != '50':
        raise RuntimeError('Explicit 50-step smoke export required')
    import psi.trainers.trainer as trainer
    trainer.should_save_training_checkpoint = checkpoint_policy
    trainer.Trainer.save_checkpoint = save_checkpoint
