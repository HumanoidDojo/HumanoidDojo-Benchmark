"""Task-local offline containers; every mount and image is explicit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

def main():
    if not sys.flags.isolated:raise RuntimeError('Use python3 -I -B')
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['fixture','render-fixture','capture','replay','renderer','policy']);p.add_argument('--workspace',required=True,type=Path);p.add_argument('--output',required=True);p.add_argument('--capture');p.add_argument('--capture-path',type=Path);p.add_argument('--allow-legacy-unbound-capture',action='store_true');p.add_argument('--ipc-root');a=p.parse_args()
    if a.mode!='replay' and (a.capture_path or a.allow_legacy_unbound_capture):raise ValueError('External/legacy capture options are replay-only')
    D=a.workspace.resolve(strict=True)
    config=json.loads((D/'inputs.json').read_text())
    bundle=Path(config['bundle']).resolve(strict=True)
    scenes=Path(config['scenes']).resolve(strict=True)
    isaac=Path(config['isaac_environment']).resolve(strict=True)
    output=(D/a.output).resolve()
    if not output.is_relative_to(D/'runs') or output.exists():raise ValueError('Output must be a new task runs directory')
    bridge_files={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in sorted((D/'bridge').iterdir()) if x.is_file()}
    version=hashlib.sha256(json.dumps(bridge_files,sort_keys=True).encode()).hexdigest()
    frozen=D/'bridge-versions'/version
    if not frozen.exists():shutil.copytree(D/'bridge',frozen)
    if {x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in frozen.iterdir() if x.is_file()}!=bridge_files:raise ValueError('Bridge version differs')
    mounts=[(D/'repo','/repo',True),(frozen,'/bridge',True)]
    script='/bridge/physics.py';extra=[a.mode]
    env=dict(HOME='/tmp/home',XDG_CACHE_HOME='/tmp/cache',XDG_CONFIG_HOME='/tmp/config',XDG_RUNTIME_DIR='/tmp/run',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',OPENBLAS_NUM_THREADS='1',HF_HOME='/tmp/hf',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='offline')
    binding=D/'checkpoint/reference-binding.json'
    checkpoint_info=json.loads((binding if binding.exists() else D/'checkpoint/integrity.json').read_text())
    env.update(DOJO_CHECKPOINT_KIND=checkpoint_info['kind'],DOJO_CHECKPOINT_SHA256=checkpoint_info['files']['model.safetensors']['sha256'],DOJO_CHECKPOINT_BINDING_SHA256=hashlib.sha256((binding if binding.exists() else D/'checkpoint/integrity.json').read_bytes()).hexdigest())
    if a.mode=='policy':
        image=config['policy_image']
        mounts += [(D/x,'/'+x,True) for x in ['weights','clip','checkpoint']]
        script='/bridge/policy_service.py';extra=[]
    else:
        image=config['renderer_image' if a.mode=='renderer' else 'control_image']
        mounts += [(bundle,'/bundle',True),(scenes,'/scenes',True)]
        if a.mode=='renderer':
            mounts.append((isaac,'/opt/isaac',True));script='/bridge/renderer_service.py';extra=[]
            env.update(USER='humanoiddojo',LOGNAME='humanoiddojo',VK_ICD_FILENAMES='/bundle/runtime/nvidia-vulkan.json',__EGL_VENDOR_LIBRARY_FILENAMES='/bundle/runtime/nvidia-egl.json')
        else:env['MUJOCO_GL']='disable'
    if a.mode=='replay':
        if bool(a.capture)==bool(a.capture_path):raise ValueError('Supply exactly one of --capture or --capture-path')
        if a.capture_path:
            if not a.capture_path.is_absolute():raise ValueError('--capture-path must be absolute')
            source=a.capture_path.resolve(strict=True)
        else:
            source=(D/a.capture).resolve(strict=True)
            if not source.is_relative_to(D/'runs'):raise ValueError('Relative capture must be from this task')
        if not source.is_dir():raise ValueError('Capture must be a directory')
        if a.allow_legacy_unbound_capture:env['DOJO_ALLOW_LEGACY_CAPTURE']='1'
        mounts.append((source,'/capture',True))
    if a.mode in ['capture','render-fixture','policy','renderer']:
        ipc=(D/a.ipc_root).resolve(strict=True)
        if not ipc.is_relative_to(D/'runs'):raise ValueError('IPC must be task-private')
        for name in (['policy','render'] if a.mode=='capture' else ['policy' if a.mode=='policy' else 'render']):
            mounts.append((ipc/name,'/'+name+'-ipc',False))
    if not re.fullmatch(r'sha256:[0-9a-f]{64}',image):raise ValueError('Immutable image ID required')
    subprocess.run(['docker','--context','default','image','inspect',image],check=True,stdout=subprocess.DEVNULL)
    env['DOJO_IMAGE']=image
    output.mkdir(parents=True)
    cmd=['docker','--context','default','run','--pull','never','--network','none','--read-only','--cap-drop','ALL','--security-opt','no-new-privileges','--memory','48g' if a.mode=='policy' else '24g','--cpus','8','--pids-limit','1024','--user',f'{os.getuid()}:{os.getgid()}','--tmpfs','/tmp:rw,exec,nosuid,size=8g,mode=1777','--tmpfs','/run:rw,nosuid,size=64m,mode=1777','--shm-size','2g','--workdir','/tmp']
    service=a.mode in ['policy','renderer']
    cmd += ['--detach'] if service else ['--rm']
    if service:cmd += ['--gpus','device=0']
    mounts.append((output,'/output',False))
    for src,dst,ro in mounts:
        src=src.resolve(strict=True)
        if ro and (src.is_relative_to(output) or output.is_relative_to(src)):raise ValueError('Output overlaps a read-only input')
        if ',' in str(src):raise ValueError('Comma in mount path')
        cmd += ['--mount',f'type=bind,src={src},dst={dst}'+(',readonly' if ro else '')]
    for key,value in env.items():cmd += ['--env',key+'='+value]
    cmd += [image,'python','-I','-B',script]+extra
    (output/'launch.json').write_text(json.dumps(dict(command=cmd,image=image,mode=a.mode,bridge_version=version,bridge_files=bridge_files,formal_denominator=0),indent=2)+'\n')
    with (output/'container.log').open('w') as log:
        result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
    if service and result.returncode==0:
        (output/'container-id.txt').write_text((output/'container.log').read_text().strip()+'\n')
    (output/'exit.json').write_text(json.dumps(dict(exit_code=result.returncode,scope='container start' if service else 'process completion'))+'\n')
    raise SystemExit(result.returncode)

if __name__=='__main__':main()
