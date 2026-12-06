"""Treat a missing optional CUDA compiler as an unavailable op, not a failed import.

The tested recipe uses supplied torch.optim.AdamW and ZeRO-2. This does not
enable unavailable DeepSpeed compiled kernels or pretend a CUDA toolkit exists.
"""
import hashlib
import json
from pathlib import Path
import sysconfig

path=Path(sysconfig.get_paths()['purelib'])/'deepspeed/git_version_info.py'
before=path.read_bytes()
expected='21994f770dc83b92e248943910240154d9c88fd4cbddecf3f841187d2479e1a8'
if hashlib.sha256(before).hexdigest()!=expected:
    raise ValueError('Unexpected DeepSpeed 0.17.6 source; refusing patch')
text=before.decode()
old='    op_compatible = builder.is_compatible()'
new='''    try:
        op_compatible = builder.is_compatible()
    except MissingCUDAException:
        op_compatible = False'''
if text.count(old)!=1:raise ValueError('DeepSpeed patch context differs')
text=text.replace('compatible_ops = dict.fromkeys(ALL_OPS.keys(), False)',
                  'from .ops.op_builder.builder import MissingCUDAException\n\ncompatible_ops = dict.fromkeys(ALL_OPS.keys(), False)').replace(old,new)
path.write_text(text)
Path('/xr1-build/deepspeed-patch.json').write_text(json.dumps(dict(version='0.17.6',
      path='deepspeed/git_version_info.py',before_sha256=expected,
      after_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
      effect='Missing CUDA toolkit -> optional compiled op unavailable; supplied AdamW/ZeRO-2 recipe only'),indent=2)+'\n')
