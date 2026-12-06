"""Stdlib launcher: all ML dependencies run in an explicit offline container."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def checked_inputs(repo, inputs, output):
    mounts = [(Path(repo).resolve(strict=True), '/repo')]
    for key, value in inputs.items():
        path = Path(value).resolve(strict=True)
        if not path.is_dir():
            raise ValueError('Input directory required: ' + key)
        mounts.append((path, '/' + key))
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Fresh output directory required; no implicit overwrite or resume')
    for source, _ in mounts:
        if ',' in str(source) or ',' in str(output):
            raise ValueError('Commas in bind mount paths are unsupported')
        if output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError('Output overlaps read-only input')
        for ancestor in source.parents:
            if ancestor.name.startswith('Dataset.v') and output.is_relative_to(ancestor):
                raise ValueError('Output must not be inside an original dataset tree')
    return mounts, output


def idle(indices):
    result = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
                                     '--format=csv,noheader,nounits'], text=True)
    devices = {int(r[0]): tuple(map(int, r[1:])) for line in result.splitlines() if (r := line.split(','))}
    for index in indices:
        if index not in devices or devices[index][0] > 1024 or devices[index][1] > 10:
            raise RuntimeError('Selected GPU occupied or unavailable: ' + str(index))
    uuids = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True)
    selected = {r.split(',')[1].strip() for r in uuids.splitlines() if int(r.split(',')[0]) in indices}
    processes = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    if any(r.split(',')[0].strip() in selected for r in processes.splitlines()):
        raise RuntimeError('Selected GPU has an active compute process')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['probe','convert','validate','train','reload'])
    for name in ['repo','output']:
        p.add_argument('--'+name, required=True, type=Path)
    for name in ['data','binding','weights','tokenizer','checkpoint','driver-bundle']:
        p.add_argument('--'+name, type=Path)
    p.add_argument('--image', required=True)
    p.add_argument('--steps', type=int, choices=[50,40000], default=50)
    args = p.parse_args()
    if not sys.flags.isolated:
        p.error('Use Python -I -B')
    if not re.fullmatch(r'(?:[^\s]+@)?sha256:[a-f0-9]{64}',args.image):
        p.error('Immutable image digest required')
    inputs = {k: getattr(args,k) for k in ['data','binding','weights','tokenizer','checkpoint'] if getattr(args,k)}
    if args.mode != 'probe' and not {'data','binding'} <= inputs.keys():
        p.error('Explicit --data and --binding are required')
    if args.mode not in {'convert','probe'} and not {'weights','tokenizer'} <= inputs.keys():
        p.error('Explicit --weights and --tokenizer are required')
    if args.mode == 'reload' and 'checkpoint' not in inputs:
        p.error('--checkpoint is required')
    mounts, output = checked_inputs(args.repo, inputs, args.output)
    indices = list(range(8)) if args.mode == 'train' else [0] if args.mode in {'reload','probe'} else []
    if indices:
        idle(indices)
    driver_args = []
    if indices and args.driver_bundle:
        # This helper validates a versioned driver file manifest and kernel version.
        sys.path.insert(0, str(args.repo.resolve() / 'portable/psi0'))
        from driver_bundle import docker_args
        driver_args = docker_args(args.driver_bundle, indices)
    elif indices:
        driver_args = ['--gpus', 'all' if len(indices)==8 else 'device=0']
    cmd = ['docker','run','--rm','--pull','never','--network','none','--read-only',
           '--cap-drop','ALL','--security-opt','no-new-privileges','--pids-limit','2048',
           '--memory','220g' if args.mode=='train' else '96g', '--shm-size','16g',
           '--user',f'{os.getuid()}:{os.getgid()}', '--tmpfs','/tmp:rw,exec,size=8g,mode=1777', '--workdir','/tmp']
    for source,target in mounts:
        cmd += ['--mount',f'type=bind,src={source},dst={target},readonly']
    cmd += ['--mount',f'type=bind,src={output},dst=/output']
    env = dict(HOME='/tmp/home',HF_HOME='/tmp/hf',XDG_CACHE_HOME='/tmp/cache',
               HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
               WANDB_MODE='disabled',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false',DOJO_IMAGE=args.image)
    env.update(NCCL_SOCKET_IFNAME='lo',GLOO_SOCKET_IFNAME='lo')
    for key,value in env.items():
        cmd += ['--env',key+'='+value]
    worker = ['/repo/portable/xr1/gpu_probe.py'] if args.mode=='probe' else ['/repo/portable/xr1/entry.py',args.mode,'--steps',str(args.steps)]
    cmd += driver_args + [args.image,'python3','-I','-B',*worker]
    output.mkdir(parents=True)
    (output/'launch.json').write_text(json.dumps(dict(mode=args.mode,image=args.image,gpus=indices,
          network='none',read_only_inputs=True,host_python_packages=False),indent=2)+'\n')
    subprocess.run(cmd,check=True)


if __name__ == '__main__':
    main()
