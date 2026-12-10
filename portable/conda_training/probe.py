"""Check the active Conda prefix, CUDA and dependency import origins."""
import argparse
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
prefix = Path(os.environ['DOJO_CONDA_PREFIX']).resolve()
assert Path(sys.prefix).resolve() == prefix and (prefix / 'conda-meta').is_dir()
assert not os.environ.get('PYTHONPATH')
for item in sys.path:
    if 'site-packages' in item and not Path(item).resolve().is_relative_to(prefix):
        raise RuntimeError('Foreign Python package directory: ' + item)
model = os.environ['DOJO_MODEL']
names = ['torch', 'numpy', 'pyarrow', 'av', 'transformers', 'safetensors']
names += ['jax', 'flax', 'optax', 'orbax.checkpoint'] if model == 'pi05' else ['accelerate']
if model in ['XR1', 'FastWAM', 'GR00T', 'XiaomiXR1']:
    names += ['deepspeed']
if model == 'XiaomiXR1':
    names += ['lightning', 'flash_attn', 'decord']
modules = {}
for name in names:
    m = importlib.import_module(name)
    origin = getattr(m, '__file__', None)
    if origin and not Path(origin).resolve().is_relative_to(prefix):
        raise RuntimeError('Dependency escaped the Conda prefix: ' + str(origin))
    modules[name] = {'version': getattr(m, '__version__', None), 'path': origin}
import torch
assert torch.cuda.is_available()
x = torch.ones(4, device='cuda', requires_grad=True)
loss = (x * x).sum()
loss.backward()
assert torch.isfinite(x.grad).all()
report = {'status': 'passed', 'scope': 'dependency_import_and_tiny_cuda_backward_not_model_training',
          'python': sys.version, 'prefix': str(prefix), 'model': model, 'modules': modules,
          'torch_cuda': torch.version.cuda, 'visible_devices': torch.cuda.device_count(),
          'gpu': torch.cuda.get_device_name(0), 'docker_used': False}
if model == 'pi05':
    import jax
    assert all(d.platform == 'gpu' for d in jax.devices())
    import jax.numpy as jnp
    matrix = jnp.ones((128, 128), dtype=jnp.bfloat16)
    loss, gradient = jax.jit(jax.value_and_grad(lambda x: jnp.mean((x @ x).astype(jnp.float32))))(matrix)
    jax.block_until_ready(gradient)
    assert bool(jnp.isfinite(gradient).all())
    report['jax_devices'] = [str(d) for d in jax.devices()]
    report['jax_compiled_gradient_finite'] = True
a.output.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2), flush=True)
