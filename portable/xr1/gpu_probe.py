"""Tiny GPU/runtime preflight, explicitly not an XR-1 or benchmark result."""
import json
from pathlib import Path
import sys
import os

assert sys.flags.isolated
interfaces=[s.split(':')[0].strip() for s in Path('/proc/self/net/dev').read_text().splitlines() if ':' in s]
if interfaces!=['lo']:raise RuntimeError('Offline container required')
Path('/tmp/home/.triton/autotune').mkdir(parents=True,exist_ok=True)
os.environ.update(LOCAL_RANK='0',RANK='0',WORLD_SIZE='1',MASTER_ADDR='127.0.0.1',MASTER_PORT='29501')
import torch
import deepspeed
from deepspeed import comm

if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
torch.cuda.set_device(0)
comm.init_distributed(dist_backend='nccl',auto_mpi_discovery=False,
                      init_method='tcp://127.0.0.1:29501',rank=0,world_size=1)
model=torch.nn.Linear(4,2).cuda()
before=model.weight.detach().clone()
optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3)
engine,_,_,_=deepspeed.initialize(model=model,optimizer=optimizer,
    config={'train_batch_size':1,'train_micro_batch_size_per_gpu':1,
            'gradient_accumulation_steps':1,'bf16':{'enabled':True},
            'zero_optimization':{'stage':2},'zero_allow_untested_optimizer':True})
loss=engine(torch.ones(1,4,device='cuda',dtype=torch.bfloat16)).float().square().mean()
engine.backward(loss);engine.step()
if not torch.isfinite(loss) or torch.equal(before.to(model.weight.dtype),model.weight.detach()):
    raise RuntimeError('Runtime optimizer step failed')
result=dict(status='passed',scope='tiny runtime preflight; not model training or benchmark success',
            torch=torch.__version__,deepspeed=deepspeed.__version__,gpu=torch.cuda.get_device_name(0),
            supplied_optimizer='torch.optim.AdamW',zero_stage=2,finite_loss=float(loss),
            image=os.environ['DOJO_IMAGE'],network=interfaces)
Path('/output/probe.json').write_text(json.dumps(result,indent=2)+'\n')
torch.distributed.destroy_process_group()
