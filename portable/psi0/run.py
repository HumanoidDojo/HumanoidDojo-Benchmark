#!/usr/bin/env python3
"""Host-side stdlib-only launcher; data and model imports occur inside Docker."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def require_idle_gpus():
    rows = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader,nounits'],text=True).splitlines()
    devices = {int(row.split(',')[0]):row.split(',')[1].strip() for row in rows}
    if not set(range(8)) <= devices.keys():
        raise RuntimeError('The frozen recipe requires eight GPUs (indices 0 through 7)')
    selected = {devices[i] for i in range(8)}
    processes = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True).splitlines()
    occupied = [row for row in processes if row.split(',')[0].strip() in selected]
    if occupied:
        raise RuntimeError('Selected GPUs still have active compute processes; no training started: '+str(occupied))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['convert', 'plan', 'validate-config', 'validate-data', 'train', 'test'])
    p.add_argument('--data', type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--weights', type=Path)
    p.add_argument('--clip', type=Path)
    p.add_argument('--task-id')
    p.add_argument('--numbering-version')
    p.add_argument('--episodes', nargs='+', type=int)
    p.add_argument('--image', help='Required GPU image repo@sha256:digest or local sha256:image-ID')
    p.add_argument('--steps', type=int, choices=[50, 40000], default=40000)
    p.add_argument('--export-smoke', action='store_true', help='Export a 50-step diagnostic checkpoint; never a formal baseline')
    p.add_argument('--memory', help='Docker memory cap, defaults to 8g CPU / 64g GPU')
    p.add_argument('--driver-bundle', type=Path, help='Explicit hashed driver snapshot when NVIDIA Container Toolkit is unavailable')
    args = p.parse_args()
    if args.export_smoke and (args.mode != 'train' or args.steps != 50):
        p.error('--export-smoke requires train --steps 50')
    model_mode = args.mode in {'plan', 'validate-config', 'validate-data', 'train'}
    if args.mode != 'test' and args.data is None:
        p.error('--data is required')
    if args.mode == 'convert' and (not args.task_id or not args.numbering_version):
        p.error('convert requires --task-id and --numbering-version')
    if model_mode and (args.weights is None or args.clip is None):
        p.error('--weights and --clip must explicitly identify downloaded snapshots')
    if args.mode in {'validate-config', 'validate-data', 'train'} and not args.image:
        p.error('GPU/model dependencies are not supplied yet: provide a verified image digest')
    if args.mode not in {'validate-config', 'validate-data', 'train'} and args.image:
        p.error('CPU commands use the repository-pinned image; --image is not accepted')
    image = args.image or (ROOT/'benchmark/runtime/image.txt').read_text().strip()
    if not re.fullmatch(r'(?:[^\s]+@)?sha256:[0-9a-f]{64}', image):
        p.error('image must be pinned by sha256 digest')
    output = args.output.resolve()
    mounts = [(ROOT, '/repo')]
    for name, target in [('data', '/data'), ('weights', '/weights'), ('clip', '/clip')]:
        value = getattr(args, name)
        if value is not None:
            value = value.resolve(strict=True)
            if not value.is_dir():
                p.error(f'--{name} must be a directory')
            mounts.append((value, target))
    for source, _ in mounts:
        if output.is_relative_to(source) or source.is_relative_to(output):
            p.error('output must not overlap the repository or any read-only input')
        for ancestor in source.parents:
            if ancestor.name.startswith('Dataset.v') and output.is_relative_to(ancestor):
                p.error('output must not be anywhere inside the original Dataset.v* tree')
        if ',' in str(source):
            p.error('Docker mount paths containing commas are not supported')
    if ',' in str(output):
        p.error('Docker mount paths containing commas are not supported')
    if args.export_smoke and output.exists():
        p.error('Smoke export requires a new output directory')
    output.mkdir(parents=True, exist_ok=True)
    if args.mode == 'train' and (output/'run').exists():
        p.error('training requires a new output directory; implicit resume is disabled')
    if args.mode == 'train':
        require_idle_gpus()
    cmd = ['/usr/bin/docker', '--context', 'default', 'run', '--rm', '--pull', 'never',
           '--network', 'none', '--read-only', '--cap-drop', 'ALL',
           '--security-opt', 'no-new-privileges', '--pids-limit', '1024',
           '--memory', args.memory or ('64g' if args.mode in {'validate-config','validate-data','train'} else '8g'),
           '--user', f'{os.getuid()}:{os.getgid()}', '--shm-size', '8g' if args.mode == 'train' else '2g',
           '--tmpfs', '/tmp:rw,exec,nosuid,size=4g,mode=1777', '--workdir', '/tmp']
    for source, target in mounts:
        cmd += ['--mount', f'type=bind,src={source},dst={target},readonly']
    cmd += ['--mount', f'type=bind,src={output},dst=/output']
    for key, value in dict(HOME='/tmp/home', PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
                           HF_HOME='/tmp/hf', XDG_CACHE_HOME='/tmp/cache', HF_HUB_OFFLINE='1',
                           HF_DATASETS_OFFLINE='1', TRANSFORMERS_OFFLINE='1', WANDB_MODE='offline',
                           WANDB_DIR='/output', WANDB_RESUME='never', PIP_NO_INDEX='1', DOJO_IMAGE=image).items():
        cmd += ['--env', f'{key}={value}']
    if args.mode == 'train':
        if args.driver_bundle:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from driver_bundle import docker_args
            cmd += docker_args(args.driver_bundle, range(8))
        else:
            cmd += ['--gpus', '8']
    cmd += [image, 'python', '-I', '-B', '/repo/portable/psi0/bootstrap.py', args.mode,
            '--steps', str(args.steps)]
    if args.export_smoke:
        cmd += ['--export-smoke']
    for key in ('task_id', 'numbering_version'):
        if getattr(args, key):
            cmd += ['--'+key.replace('_','-'), getattr(args, key)]
    if args.episodes is not None:
        cmd += ['--episodes', *map(str, args.episodes)]
    subprocess.run(cmd, check=True)


if __name__ == '__main__':
    main()
