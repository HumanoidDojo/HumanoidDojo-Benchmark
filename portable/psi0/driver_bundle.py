"""Explicit alternative to NVIDIA Container Toolkit for a verified driver snapshot.

Only device nodes and the hashed driver bundle cross the host boundary. Python,
CUDA user libraries and model dependencies still come from the pinned image.
"""
import hashlib
import json
from pathlib import Path
import stat
import subprocess


def docker_args(bundle, indices):
    root = Path(bundle).resolve(strict=True)
    if ',' in str(root):
        raise ValueError('Driver path cannot contain commas')
    receipt = json.loads((root/'manifest.json').read_text())
    if receipt.get('schema') != 'humanoiddojo-driver-bundle-v1':
        raise ValueError('Unknown driver bundle schema')
    versions = set(subprocess.check_output(
        ['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
        text=True).splitlines())
    if versions != {receipt['driver_version']}:
        raise ValueError('Driver snapshot differs from the active kernel driver')
    files = receipt['files']
    if not {'lib/libcuda.so.1', 'lib/libnvidia-ml.so.1', 'bin/nvidia-smi'} <= files.keys():
        raise ValueError('Incomplete driver snapshot')
    for relative, row in files.items():
        p = root/relative
        if Path(relative).is_absolute() or '..' in Path(relative).parts or not p.resolve().is_relative_to(root):
            raise ValueError('External driver bundle path')
        if not p.is_file() or p.stat().st_size != row['bytes']:
            raise ValueError('Driver file is missing or truncated: '+relative)
        h = hashlib.sha256()
        with p.open('rb') as f:
            for block in iter(lambda: f.read(8 << 20), b''):
                h.update(block)
        if h.hexdigest() != row['sha256']:
            raise ValueError('Driver hash differs: '+relative)
    present = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
    if present != set(files) | {'manifest.json'}:
        raise ValueError('Unlisted driver bundle files')
    args = ['--mount', f'type=bind,src={root},dst=/dojo-driver,readonly',
            '--env', 'LD_LIBRARY_PATH=/dojo-driver/lib',
            '--env', 'DOJO_DRIVER_BUNDLE=humanoiddojo-driver-bundle-v1']
    for name in ['nvidiactl', 'nvidia-uvm', 'nvidia-uvm-tools', *['nvidia'+str(i) for i in indices]]:
        p = Path('/dev')/name
        if not stat.S_ISCHR(p.stat().st_mode):
            raise ValueError('Expected NVIDIA device node: '+name)
        args += ['--device', str(p)]
    return args
