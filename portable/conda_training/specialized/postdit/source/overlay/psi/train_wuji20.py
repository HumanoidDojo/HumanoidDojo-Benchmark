"""Save complete checkpoints locally before publishing verified shared copies."""
from datetime import timedelta
from functools import wraps
from pathlib import Path
import hashlib
import json
import os
import runpy
import shutil
import sys
import zipfile

ROOT = Path(os.environ.get('PSI_ROOT', '/gaozt-test1/guoerxin/guobench/models/Psi0'))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent/'code'))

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
    expected = hashlib.sha256()
    with source.open('rb') as reader, destination.open('xb') as writer:
        for block in iter(lambda: reader.read(32*1024**2), b''):
            writer.write(block)
            expected.update(block)
        writer.flush()
        os.fsync(writer.fileno())
    actual = hashlib.sha256()
    with destination.open('rb') as reader:
        for block in iter(lambda: reader.read(32*1024**2), b''):
            actual.update(block)
    assert actual.digest() == expected.digest(), destination
    return dict(bytes=destination.stat().st_size, sha256=actual.hexdigest())

def save_checkpoint(self, global_step):
    accelerator = self.accelerator
    local = (Path(os.environ.get('DEX_CHECKPOINT_CACHE','/root/.cache'))/'psi0-s02-wuji20-tactile-checkpoints')/self.run_name/f'ckpt_{global_step}'
    shared = Path(self.project_dir)/'checkpoints'/f'ckpt_{global_step}'
    partial = shared.with_name('.'+shared.name+'.partial')
    accelerator.save_state(str(local))
    accelerator.wait_for_everyone()
    result = [None]
    if accelerator.is_main_process:
        try:
            required = ['model.safetensors', 'optimizer.bin', 'scheduler.bin',
                        *[f'random_states_{rank}.pkl' for rank in range(accelerator.num_processes)]]
            assert all((local/name).is_file() for name in required)
            assert zipfile.is_zipfile(local/'optimizer.bin')
            assert zipfile.is_zipfile(local/'scheduler.bin')
            assert not shared.exists() and not partial.exists()
            partial.mkdir(parents=True)
            hashes = {}
            for source in sorted(local.iterdir()):
                if source.is_file():
                    hashes[source.name] = copy_verified(source, partial/source.name)
            from checkpoint_bundle import write_assets
            write_assets(partial,self.cfg)
            (partial/'integrity.json').write_text(json.dumps(
                dict(step=global_step,files=hashes),indent=2)+'\n')
            partial.rename(shared)
            print('CHECKPOINT_PUBLISHED_AND_VERIFIED',str(shared),flush=True)
        except Exception as error:
            result[0] = repr(error)
    dist.broadcast_object_list(result, src=0)
    if result[0] is not None:
        raise RuntimeError(f'Checkpoint publication failed, local snapshot retained at {local}: {result[0]}')
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        shutil.rmtree(local)
    accelerator.wait_for_everyone()
    report(accelerator.process_index, last_saved_step=global_step, checkpoint=str(shared))
    if accelerator.is_main_process:
        dirs=sorted(shared.parent.glob('ckpt_*'), key=lambda p:int(p.name.split('_')[-1]))
        for p in dirs[:-3]:shutil.rmtree(p)
    accelerator.wait_for_everyone()
    return str(shared)

Accelerator.__init__ = initialize
Trainer.save_checkpoint = save_checkpoint
# Store the run and checkpoints directly in the user-requested directory.
Trainer.project_dir = property(lambda self: self.cfg.train.output_dir)
# DataLoader spawn workers must install the same augmentation as rank processes.
from wuji20_runtime import apply, report
apply()

if __name__ == '__main__':
    rank=int(os.environ.get('RANK',0))
    try:
        runpy.run_path(str(Path(__file__).resolve().parent/'train_core.py'), run_name='__main__')
        report(rank,status='completed',latest_step=40000)
    except BaseException as error:
        report(rank,status='failed',error=repr(error))
        raise
