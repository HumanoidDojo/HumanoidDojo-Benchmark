"""Container-only V4 native view, XR-1 Stage3 training and independent reload."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import prepare, sha, snapshot, write


def isolation():
    if not sys.flags.isolated:
        raise RuntimeError('Python -I is required')
    mounts = {line.split()[4]: line.split()[5].split(',') for line in Path('/proc/self/mountinfo').read_text().splitlines()}
    for path in ['/repo', '/data', '/binding']:
        if 'ro' not in mounts.get(path, []):
            raise RuntimeError('Read-only input mount required: ' + path)
    for path in ['/weights', '/tokenizer', '/checkpoint', '/dojo-driver']:
        if Path(path).exists() and 'ro' not in mounts.get(path, []):
            raise RuntimeError('Read-only resource mount required: ' + path)
    if 'ro' not in mounts.get('/', []) or 'rw' not in mounts.get('/output', []):
        raise RuntimeError('Read-only root and separate writable output required')
    interfaces = [s.split(':')[0].strip() for s in Path('/proc/self/net/dev').read_text().splitlines() if ':' in s]
    if interfaces != ['lo']:
        raise RuntimeError('Offline network namespace required')
    for path in ['/gaozt-test1', '/home/wbc', '/pfs']:
        if Path(path).exists():
            raise RuntimeError('Broad host directory exposed: ' + path)
    return dict(python=sys.version, isolated=True, interfaces=interfaces,
                image=os.environ['DOJO_IMAGE'], mounts={p: mounts[p] for p in ['/', '/repo', '/data', '/binding', '/output']})


def verify(root, rows):
    if snapshot(root) != rows:
        raise ValueError('Input file set, size or SHA256 differs: ' + str(root))


def activate(overlay):
    sys.path[:0] = [str(overlay), str(overlay / 'source')]
    import h01_data
    import h01_training
    import lerobot
    if not Path(lerobot.__file__).resolve().is_relative_to(overlay / 'source'):
        raise RuntimeError('Unexpected lerobot import')
    h01_training.TOKENIZER = Path('/tokenizer')
    return h01_data, h01_training


def adapter_identity():
    root = Path('/repo/portable/xr1')
    return {name: sha(root/name) for name in ['prepare.py','entry.py','worker.py','run.py']}


def dataset_check(data_module, binding, output):
    import torch
    dataset = data_module.H01Dataset('/data')
    if len(dataset.episodes) != 50:
        raise ValueError('This H01 acceptance recipe requires all 50 training episodes')
    offset = 0
    checks = []
    for ep in dataset.episodes:
        size = len(ep['state'])
        for idx in [offset, offset + size - 1]:
            item = dataset[idx]
            if item['observation.state'].shape != (46,) or item['action'].shape != (50, 78):
                raise ValueError('XR-1 view shape differs')
            image = item[data_module.IMAGE_KEY]
            if image.shape != (3, 480, 640) or not torch.isfinite(image).all() or image.min() < 0 or image.max() > 1:
                raise ValueError('Decoded image contract differs')
        last = dataset[offset + size - 1]
        if last['action_is_pad'][0] or not last['action_is_pad'][1:].all():
            raise ValueError('Episode-end padding crosses an episode boundary')
        checks.append(dict(episode_index=ep['episode_index'], frames=size, decoded_frames=2))
        offset += size
    metadata = dataset.metadata()
    write(output / 'view.json', dict(schema='humanoiddojo-xr1-v4-view-v1', status='passed',
          dataset_version=binding['dataset_version'], task_id=binding['task_id'],
          source_binding_sha256=sha('/binding/data.json'), split='all_50_train',
          conversion='read_only_native_modality_mapping', statistics_source='all_50_train_only',
          data=metadata, episode_checks=checks))
    return dataset, metadata


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['convert', 'validate', 'train', 'reload', 'worker'])
    p.add_argument('--steps', type=int, choices=[50, 40000], default=50)
    args = p.parse_args()
    iso = isolation()
    output = Path('/output')
    if args.mode == 'worker':
        _, trainer = activate(output / 'overlay')
        trainer.train(json.loads((output / 'train-config.json').read_text()))
        return
    binding = json.loads(Path('/binding/data.json').read_text())
    if binding.get('dataset_version') != 'Dataset.v4' or binding.get('task_id') != 'H01':
        raise ValueError('Only the explicitly bound V4 H01 acceptance dataset is supported')
    verify('/data', binding['files'])
    write(output / 'isolation.json', iso)
    write(output / 'environment.json', {d.metadata['Name']: d.version for d in importlib.metadata.distributions()})
    overlay = prepare('/repo', output / 'overlay')
    data_module, trainer = activate(overlay)
    dataset, metadata = dataset_check(data_module, binding, output)
    if args.mode == 'convert':
        return
    for root, name in [('/weights', 'weights.json'), ('/tokenizer', 'tokenizer.json')]:
        verify(root, json.loads((Path('/binding') / name).read_text())['files'])
    if args.mode == 'validate':
        write(output / 'validation.json', trainer.cpu_validation(dataset, Path('/weights')))
        return
    if args.mode == 'train':
        config = dict(data=metadata, gpus=list(range(8)), steps=args.steps,
                      smoke_steps=50 if args.steps == 50 else 0, save_steps=args.steps,
                      per_gpu_batch_size=1, gradient_accumulation_steps=1 if args.steps == 50 else 4,
                      effective_batch_size=8 if args.steps == 50 else 32,
                      data_workers=2, learning_rate=1e-4, resume_checkpoint=None,
                      initial_checkpoint='/weights', output_dir='/output/run')
        (output / 'run').mkdir()
        write(output / 'train-config.json', config)
        start = time.monotonic()
        subprocess.run([sys.executable, '-I', '-B', '-m', 'torch.distributed.run',
                        '--nnodes=1', '--node-rank=0', '--master-addr=127.0.0.1', '--master-port=29500',
                        '--nproc-per-node=8', '/repo/portable/xr1/worker.py'], check=True)
        result = trainer.validate_training_checkpoints(output / 'run', 0, config)
        checkpoint = output / 'run' / f'checkpoint-{args.steps}'
        from safetensors import safe_open
        import torch
        changed = []
        with safe_open('/weights/model.safetensors',framework='pt') as base, safe_open(str(checkpoint/'pretrained_model/model.safetensors'),framework='pt') as final:
            for name in sorted(trainer.PROJECTIONS):
                old,new=base.get_tensor(name),final.get_tensor(name)
                initialized=torch.zeros_like(new)
                initialized[tuple(slice(0,n) for n in old.shape)]=old
                if not torch.isfinite(new).all():
                    raise ValueError('Export contains nonfinite projection tensors')
                if not torch.equal(initialized,new):changed.append(name)
        if not changed:
            raise ValueError('No tested trainable projection changed from initialization')
        files = snapshot(checkpoint / 'pretrained_model')
        write(checkpoint / 'integrity.json', dict(schema='humanoiddojo-xr1-checkpoint-v1',
              kind='diagnostic_short_training' if args.steps == 50 else 'training_export',
              steps=args.steps, source_binding_sha256=sha('/binding/data.json'),
              initial_weights_binding_sha256=sha('/binding/weights.json'),
              tokenizer_binding_sha256=sha('/binding/tokenizer.json'),
              overlay_sha256=sha(output / 'overlay/overlay.json'),
              adapter_identity=adapter_identity(), image=os.environ['DOJO_IMAGE'],
              train_config_sha256=sha(output/'train-config.json'), files=files))
        write(output / 'training.json', dict(status='passed', validation=result,
              changed_projection_tensors=changed,
              elapsed_seconds=time.monotonic()-start, formal_baseline=False,
              checkpoint_integrity_sha256=sha(checkpoint / 'integrity.json')))
        return
    import torch
    receipt = json.loads(Path('/checkpoint/integrity.json').read_text())
    if receipt['adapter_identity'] != adapter_identity() or receipt['image'] != os.environ['DOJO_IMAGE']:
        raise ValueError('Checkpoint adapter/image binding differs')
    if receipt['source_binding_sha256'] != sha('/binding/data.json') or receipt['tokenizer_binding_sha256'] != sha('/binding/tokenizer.json'):
        raise ValueError('Checkpoint dataset/tokenizer binding differs')
    if receipt['initial_weights_binding_sha256'] != sha('/binding/weights.json') or receipt['overlay_sha256'] != sha(output / 'overlay/overlay.json'):
        raise ValueError('Checkpoint source/base binding differs')
    verify('/checkpoint/pretrained_model', receipt['files'])
    saved = json.loads(Path('/checkpoint/data_features.json').read_text())
    if saved != metadata:
        raise ValueError('Reload normalization/input metadata differs')
    policy, report = trainer.build_policy(Path('/checkpoint/pretrained_model'))
    if report['expanded_projections'] or report['unused_stage1_and_latent_supervision_tensors']:
        raise ValueError('Trained checkpoint must reload without projection expansion or unused tensors')
    policy = policy.to('cuda').eval()
    samples = []
    from torch.utils.data import default_collate
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for i in [0, len(dataset)//2, len(dataset)-1]:
            batch = default_collate([dataset[i]])
            batch = {k: v for k,v in batch.items() if k.startswith('observation.') or k == 'task'}
            batch = {k: v.to('cuda') if isinstance(v, torch.Tensor) else v for k,v in batch.items()}
            policy.reset(action_horizon=50, ensemble=False)
            torch.manual_seed(42)
            action = torch.stack(list(policy.select_action(batch)), dim=1)
            if action.shape != (1, 50, 78) or not torch.isfinite(action).all():
                raise ValueError('Reload action contract failed')
            decoded = action.float()*dataset.stats['action']['std'].to('cuda')+dataset.stats['action']['mean'].to('cuda')
            if not torch.isfinite(decoded).all():
                raise ValueError('Action denormalization failed')
            samples.append(dict(index=i, shape=list(action.shape), finite=True, denormalized_finite=True))
    write(output / 'reload.json', dict(status='passed', weight_loading=report, samples=samples,
          checkpoint_integrity_sha256=sha('/checkpoint/integrity.json'), closed_loop='not_run'))


if __name__ == '__main__':
    main()
