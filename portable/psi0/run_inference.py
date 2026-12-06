#!/usr/bin/env python3
"""Explicit, offline, read-only inputs for a diagnostic checkpoint inference check."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    if not sys.flags.isolated:
        raise RuntimeError('Use python -I -B')
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint', 'data', 'weights', 'clip', 'output']:
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--image', required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--driver-bundle', type=Path)
    parser.add_argument('--allow-desktop-process', action='append', default=[])
    args = parser.parse_args()
    if not re.fullmatch(r'(?:[^\s]+@)?sha256:[0-9a-f]{64}', args.image):
        parser.error('Immutable image digest required')
    output = args.output.resolve()
    inputs = [(ROOT, '/repo')]
    for name in ['checkpoint', 'data', 'weights', 'clip']:
        p = getattr(args, name).resolve(strict=True)
        if not p.is_dir():
            parser.error('Input must be a directory: '+name)
        inputs.append((p, '/'+name))
    for p, _ in inputs:
        if output.is_relative_to(p) or p.is_relative_to(output):
            parser.error('Output overlaps an input')
        if ',' in str(p):
            parser.error('Commas in mount paths are unsupported')
    if any(p.name.startswith('Dataset.v') for p in [output, *output.parents]):
        parser.error('Output cannot be in an original dataset tree')
    if output.exists() or ',' in str(output):
        parser.error('Provide a new output directory without commas')
    rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader,nounits'], text=True).splitlines()
    devices = {int(row.split(',')[0]): row.split(',')[1].strip() for row in rows}
    if args.gpu not in devices:
        parser.error('Selected GPU does not exist')
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from gpu_guard import check_gpu
    admitted = check_gpu(devices[args.gpu], args.allow_desktop_process)
    output.mkdir(parents=True)
    (output/'gpu-admission.json').write_text(json.dumps(dict(desktop_processes=admitted),indent=2)+'\n')
    cmd = ['docker', '--context', 'default', 'run', '--rm', '--pull', 'never', '--network', 'none',
           '--read-only', '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges', '--memory', '64g',
           '--pids-limit', '512', '--user', f'{os.getuid()}:{os.getgid()}', '--shm-size', '2g',
           '--tmpfs', '/tmp:rw,exec,nosuid,size=4g,mode=1777', '--workdir', '/tmp']
    if args.driver_bundle:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from driver_bundle import docker_args
        cmd += docker_args(args.driver_bundle, [args.gpu])
    else:
        cmd += ['--gpus', 'device='+devices[args.gpu]]
    for source, target in inputs:
        cmd += ['--mount', f'type=bind,src={source},dst={target},readonly']
    cmd += ['--mount', f'type=bind,src={output},dst=/output']
    for key, value in dict(HOME='/tmp/home', HF_HOME='/tmp/hf', XDG_CACHE_HOME='/tmp/cache',
                           HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                           PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', WANDB_MODE='offline',
                           DOJO_IMAGE=args.image).items():
        cmd += ['--env', key+'='+value]
    cmd += [args.image, 'python', '-I', '-B', '/repo/portable/psi0/inference_check.py']
    subprocess.run(cmd, check=True)


if __name__ == '__main__':
    main()
