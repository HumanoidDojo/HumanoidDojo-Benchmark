"""Global-batch aligned sampling and atomic, full-state ZeRO-2 recovery."""
from pathlib import Path
import hashlib
import json
import math
import os
import pickle
import random
import shutil
import uuid
import numpy as np
import torch
from torch.utils.data import DistributedSampler
from torchdata.stateful_dataloader import StatefulDataLoader
from lightning.pytorch.callbacks import Callback


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state() if torch.cuda.is_initialized() else None}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None:
        torch.cuda.set_rng_state(state['cuda'])


class AlignedSampler(DistributedSampler):
    def __init__(self, dataset, num_replicas=None, rank=None, shuffle=True, seed=0, micro_batch=4, accumulation=2):
        super().__init__(dataset, num_replicas=num_replicas, rank=rank, shuffle=shuffle, seed=seed, drop_last=False)
        self.quantum = self.num_replicas * micro_batch * accumulation
        self.total_size = math.ceil(len(dataset) / self.quantum) * self.quantum
        self.num_samples = self.total_size // self.num_replicas

    def __iter__(self):
        if self.shuffle:
            generator = torch.Generator().manual_seed(self.seed + self.epoch)
            indices = torch.randperm(len(self.dataset), generator=generator).tolist()
        else:
            indices = list(range(len(self.dataset)))
        missing = self.total_size - len(indices)
        if missing:
            indices += (indices * math.ceil(missing / len(indices)))[:missing]
        return AlignedIterator(indices[self.rank:self.total_size:self.num_replicas], self.epoch)

    def state_dict(self):
        return {'epoch': self.epoch, 'seed': self.seed, 'samples': self.num_samples, 'quantum': self.quantum}

    def load_state_dict(self, state):
        assert state['seed'] == self.seed and state['samples'] == self.num_samples and state['quantum'] == self.quantum
        self.epoch = state['epoch']


class AlignedIterator:
    def __init__(self, indices, epoch):
        self.indices = indices; self.epoch = epoch; self.cursor = 0
    def __iter__(self): return self
    def __next__(self):
        if self.cursor == len(self.indices): raise StopIteration
        value = self.indices[self.cursor]; self.cursor += 1; return value
    def state_dict(self): return {'cursor': self.cursor, 'epoch': self.epoch}
    def load_state_dict(self, state):
        assert state['epoch'] == self.epoch and 0 <= state['cursor'] <= len(self.indices)
        self.cursor = state['cursor']


class DatasetRNGState:
    """Snapshot augmentation RNG after each worker's committed fetch."""
    def state_dict(self):
        return {'rng_blob': pickle.dumps((random.getstate(), np.random.get_state(), torch.get_rng_state()), protocol=5)}

    def load_state_dict(self, state):
        if 'rng_blob' in state:
            python, numpy, cpu = pickle.loads(state['rng_blob'])
        else:
            def tuples(value):
                return tuple(tuples(x) for x in value) if isinstance(value, (list, tuple)) else value
            python, numpy, cpu = tuples(state['python']), tuple(state['numpy']), state['torch']
        random.setstate(python)
        np.random.set_state(numpy)
        torch.set_rng_state(cpu)


class RankStatefulLoader(StatefulDataLoader):
    def __init__(self, *args, resume_checkpoint=None, **kwargs):
        self.resume_checkpoint = Path(resume_checkpoint) if resume_checkpoint else None
        super().__init__(*args, **kwargs)

    def load_state_dict(self, state):
        if self.resume_checkpoint is not None:
            rank = torch.distributed.get_rank()
            extra = torch.load(self.resume_checkpoint / ('rank-%05d.pt' % rank), map_location='cpu', weights_only=False)
            state = extra['loader']
        return super().load_state_dict(state)


def signature(value):
    digest = hashlib.sha256()
    def visit(item):
        if torch.is_tensor(item):
            flat = item.detach().reshape(-1)
            digest.update(str((str(item.dtype), tuple(item.shape))).encode())
            if flat.numel():
                sample = torch.cat([flat[:32], flat[-32:]]).contiguous().cpu().view(torch.uint8)
                digest.update(sample.numpy().tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=str):
                digest.update(str(key).encode()); visit(item[key])
        elif isinstance(item, (list, tuple)):
            for child in item: visit(child)
        else:
            digest.update(repr(item).encode())
    visit(value)
    return digest.hexdigest()


class AtomicRecovery(Callback):
    def __init__(self, output, interval=5000, resume_checkpoint=None, binding=None):
        self.output = Path(output)
        self.interval = interval
        self.resume = Path(resume_checkpoint) if resume_checkpoint else None
        self.binding = binding or {}
        self.last = 0
        self.pending_rng = None

    def on_train_start(self, trainer, module):
        self.last = trainer.global_step
        if self.resume:
            meta = json.loads((self.resume / 'complete.json').read_text())
            assert meta['step'] == trainer.global_step and meta['binding'] == self.binding
            extra = torch.load(self.resume / ('rank-%05d.pt' % trainer.global_rank), map_location='cpu', weights_only=False)
            assert signature(module.state_dict()) == extra['model_signature'], 'Model did not restore'
            assert signature(trainer.optimizers[0].state_dict()) == extra['optimizer_signature'], 'Optimizer did not restore'
            assert signature([s.scheduler.state_dict() for s in trainer.lr_scheduler_configs]) == extra['scheduler_signature'], 'Scheduler did not restore'
            self.pending_rng = extra['rng']
            torch.distributed.barrier()
            if trainer.is_global_zero:
                (self.output / 'resume_verified.json').write_text(json.dumps({'passed': True, 'step': trainer.global_step, 'checkpoint': str(self.resume), 'model_optimizer_scheduler_restored': True}) + '\n')

    def on_train_batch_start(self, trainer, module, batch, batch_idx):
        if self.pending_rng is not None:
            restore_rng(self.pending_rng)
            self.pending_rng = None

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        step = trainer.global_step
        if step == self.last:
            return
        self.last = step
        if step and step % self.interval == 0:
            self.save(trainer, module)

    def save(self, trainer, module):
        rank = trainer.global_rank
        step = trainer.global_step
        root = self.output / 'checkpoints'
        root.mkdir(exist_ok=True)
        final = root / ('step-%08d' % step)
        path = str(root / ('.step-%08d-' % step + uuid.uuid4().hex + '.pending')) if trainer.is_global_zero else None
        objects = [path]
        torch.distributed.broadcast_object_list(objects, src=0)
        pending = Path(objects[0])
        if trainer.is_global_zero:
            assert not final.exists()
            assert shutil.disk_usage(root).free > 500 * 1024**3, 'Checkpoint disk reserve below 500 GiB'
            pending.mkdir()
        torch.distributed.barrier()
        rng = rng_state()
        extra = {'step': step, 'epoch': trainer.current_epoch, 'rng': rng, 'loader': trainer.train_dataloader.state_dict(), 'model_signature': signature(module.state_dict()), 'optimizer_signature': signature(trainer.optimizers[0].state_dict()), 'scheduler_signature': signature([s.scheduler.state_dict() for s in trainer.lr_scheduler_configs])}
        torch.save(extra, pending / ('rank-%05d.pt' % rank))
        trainer.save_checkpoint(str(pending), weights_only=False)
        torch.distributed.barrier()
        if trainer.is_global_zero:
            files = {}
            for path in sorted(pending.rglob('*')):
                if path.is_file():
                    with path.open('rb') as stream:
                        sha = hashlib.file_digest(stream, 'sha256').hexdigest()
                    files[str(path.relative_to(pending))] = {'bytes': path.stat().st_size, 'sha256': sha}
            assert len(list(pending.glob('rank-*.pt'))) == 8
            assert len(list(pending.rglob('*optim_states.pt'))) == 8
            assert list(pending.rglob('*model_states.pt'))
            previous = self.output / 'progress.json'
            elapsed = json.loads(previous.read_text()).get('elapsed_training_seconds', 0.) if previous.exists() else 0.
            meta = {'passed': True, 'step': step, 'world_size': 8, 'global_batch': 64, 'binding': self.binding, 'elapsed_training_seconds': elapsed, 'files': files}
            (pending / 'complete.json').write_text(json.dumps(meta, indent=2) + '\n')
            os.rename(pending, final)
            pointer = root / ('.latest-' + uuid.uuid4().hex + '.json')
            pointer.write_text(json.dumps({'step': step, 'path': str(final)}) + '\n')
            os.replace(pointer, root / 'latest.json')
            from archive_support import archive_checkpoint
            archive_checkpoint(final,step)
            print('CHECKPOINT_COMPLETE', step, str(final), flush=True)
        torch.distributed.barrier()
        restore_rng(rng)


def resolve_resume(output, requested):
    if not requested:
        return None
    path = Path(requested) if requested != 'auto' else Path(json.loads((Path(output) / 'checkpoints/latest.json').read_text())['path'])
    meta = json.loads((path / 'complete.json').read_text())
    assert meta['passed'] and meta['world_size'] == 8 and meta['global_batch'] == 64
    assert 0 < meta['step'] < 40000
    return path
