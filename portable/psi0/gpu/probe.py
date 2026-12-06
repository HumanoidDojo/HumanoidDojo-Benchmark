"""Tiny real CUDA operations to validate the image/driver interface before loading weights."""
import json
from pathlib import Path
import sys
import torch
import flash_attn

if not sys.flags.isolated or torch.cuda.device_count() != 8:
    raise RuntimeError('Expected isolated Python with exactly eight visible GPUs')
devices = []
for i in range(8):
    with torch.cuda.device(i):
        a = torch.ones((64,64),dtype=torch.bfloat16,device=f'cuda:{i}')
        result = a @ a
        torch.cuda.synchronize(i)
        if not torch.all(result == 64).item():
            raise RuntimeError('CUDA matrix operation failed')
        devices.append(dict(index=i,name=torch.cuda.get_device_name(i),
                            capability=list(torch.cuda.get_device_capability(i))))
        del a,result
        torch.cuda.empty_cache()
Path('/output/gpu-probe.json').write_text(json.dumps(dict(status='passed',devices=devices,
    torch=torch.__version__,cuda=torch.version.cuda,flash_attn=flash_attn.__version__,
    operation='64x64 bfloat16 matrix multiplication on each GPU; no model or data loaded'),indent=2)+'\n')
print('CUDA_PROBE_PASSED: eight GPUs')
