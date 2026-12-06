"""Use the existing Psi0 trainer, exporting inference weights only at update 40000."""
from datetime import timedelta
from functools import wraps
from pathlib import Path
import json
import math
import os
import runpy
import shutil
import sys
import tempfile
import time

from common import ROOT, JOB_DIR, now, read_json, write_json, sha256, tensor_header

sys.path[:0] = [str(ROOT), str(ROOT / 'src'), str(ROOT / 'scripts')]
import torch.distributed as dist
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs
from psi.trainers.trainer import Trainer

original_initialize = Accelerator.__init__


@wraps(original_initialize)
def initialize(self, *args, **kwargs):
    handlers = list(kwargs.pop('kwargs_handlers', None) or [])
    handlers.append(InitProcessGroupKwargs(timeout=timedelta(minutes=60)))
    kwargs['kwargs_handlers'] = handlers
    return original_initialize(self, *args, **kwargs)


def copy_verified(source, destination):
    with Path(source).open('rb') as reader, Path(destination).open('xb') as writer:
        shutil.copyfileobj(reader, writer, length=32 * 1024**2)
        writer.flush()
        os.fsync(writer.fileno())
    expected, actual = sha256(source), sha256(destination)
    if actual != expected:
        raise IOError(f'Final weight copy differs: {destination}')
    return dict(bytes=Path(destination).stat().st_size, sha256=actual)


def save_checkpoint(self, global_step):
    if global_step != 40000 or self.max_training_steps != 40000:
        raise RuntimeError('Only the final 40000-step weight may be saved')
    accelerator = self.accelerator
    accelerator.wait_for_everyone()
    result = [None]
    local = None
    started = time.monotonic()
    if accelerator.is_main_process:
        try:
            if shutil.disk_usage(tempfile.gettempdir()).free < 20 * 1024**3:
                raise RuntimeError('At least 20 GiB of local temporary space is required')
            local = Path(tempfile.mkdtemp(prefix='psi0-final40000-'))
            print('\nPSI_CHECKPOINT ' + json.dumps(dict(step=40000, status='saving', time=now())), flush=True)
            accelerator.save_model(self.model, str(local), max_shard_size='20GB', safe_serialization=True)
            model = local / 'model.safetensors'
            header = tensor_header(model)
            assert any(key.startswith('action_header.') for key in header)
            assert any(key.startswith('vlm_model.') for key in header)
            destination = Path(self.project_dir) / 'checkpoints/ckpt_40000'
            partial = destination.with_name('.ckpt_40000.partial')
            if destination.exists() or partial.exists():
                raise FileExistsError(f'Refusing to replace an existing export: {destination}')
            partial.mkdir(parents=True)
            files = {'model.safetensors': copy_verified(model, partial / 'model.safetensors')}
            for name in ('run_config.json', 'dataset_statistics.json', 'joint_training_audit.json'):
                source = Path(self.project_dir) / name
                if source.is_file():
                    shutil.copy2(source, partial / name)
            write_json(partial / 'progress.json', dict(global_step=40000, target_steps=40000, resume_state_saved=False))
            write_json(partial / 'integrity.json', dict(step=40000, files=files,
                       resume_state_saved=False, exported_tensors=len(header),
                       pretrained_base=str(self.model_cfg.model_name_or_path), published_at=now()))
            partial.rename(destination)
            shutil.rmtree(local)
            local = None
            print('\nPSI_CHECKPOINT ' + json.dumps(dict(step=40000, status='saved', path=str(destination),
                  checkpoint_seconds=time.monotonic() - started, time=now())), flush=True)
        except Exception as error:
            result[0] = f'{type(error).__name__}: {error}; local export retained at {local}'
    dist.broadcast_object_list(result, src=0)
    if result[0]:
        raise RuntimeError(result[0])
    accelerator.wait_for_everyone()
    return str(Path(self.project_dir) / 'checkpoints/ckpt_40000')


original_step = Trainer.step
original_log = Trainer.log


@wraps(original_step)
def step(self, *args, **kwargs):
    if not hasattr(self, '_office_started'):
        self._office_started = time.monotonic()
        self._office_loss_window = []
    return original_step(self, *args, **kwargs)


@wraps(original_log)
def log(self, metrics, *args, **kwargs):
    original_log(self, metrics, *args, **kwargs)
    if not self.accelerator.is_main_process:
        return
    value = next((value for key, value in metrics.items()
                  if str(key).startswith('train') and str(key).endswith('loss')), None)
    if value is None:
        return
    loss = float(value.detach().float().item() if hasattr(value, 'detach') else value)
    if not math.isfinite(loss):
        raise FloatingPointError('Non-finite training loss')
    self._office_loss_window.append(loss)
    completed = self.global_step + 1
    if completed % 10 == 0 or completed == self.max_training_steps:
        record = dict(step=completed, loss=sum(self._office_loss_window) / len(self._office_loss_window),
                      lr=float(self.lr), elapsed_training_seconds=time.monotonic() - self._office_started,
                      loss_scope='rank0_average_of_logged_updates', time=now())
        print('\nPSI_PROGRESS ' + json.dumps(record), flush=True)
        self._office_loss_window.clear()


Accelerator.__init__ = initialize
Trainer.project_dir = property(lambda self: self.cfg.train.output_dir)
Trainer.save_checkpoint = save_checkpoint
Trainer.step = step
Trainer.log = log
from joint_runtime import apply
apply()

if __name__ == '__main__':
    runpy.run_path(str(JOB_DIR / 'train_entry.py'), run_name='__main__')
