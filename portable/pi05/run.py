"""Launch pi0.5 in an immutable offline image with explicit read-only inputs."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['probe','convert','train','reload'])
    for key in ['repo','output']:p.add_argument('--'+key,type=Path,required=True)
    for key in ['data','binding','tokenizer','weights','checkpoint','driver-bundle']:p.add_argument('--'+key,type=Path)
    p.add_argument('--image',required=True)
    p.add_argument('--steps',type=int,choices=[1,50,40000],default=50)
    a=p.parse_args()
    if not sys.flags.isolated or not sys.flags.dont_write_bytecode:p.error('Use python3 -I -B')
    if not re.fullmatch(r'(?:[^\s]+@)?sha256:[a-f0-9]{64}',a.image):p.error('Immutable image required')
    inputs={k:getattr(a,k) for k in ['data','binding','tokenizer','weights','checkpoint'] if getattr(a,k)}
    if a.mode!='probe' and not {'data','binding','tokenizer'}<=inputs.keys():p.error('Explicit data, binding and tokenizer required')
    if a.mode=='train' and 'weights' not in inputs:p.error('Explicit base weights required')
    if a.mode=='reload' and 'checkpoint' not in inputs:p.error('Explicit saved checkpoint required')
    spec=importlib.util.spec_from_file_location('dojo_xr1_launcher',Path(__file__).resolve().parents[1]/'xr1/run.py');helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    mounts,output=helper.checked_inputs(a.repo,inputs,a.output)
    indices=list(range(8)) if a.mode in {'probe','train'} else [0] if a.mode=='reload' else []
    gpu=[]
    if indices:
        helper.idle(indices)
        if a.driver_bundle:
            sys.path.insert(0,str(a.repo.resolve()/'portable/psi0'))
            from driver_bundle import docker_args
            gpu=docker_args(a.driver_bundle,indices)
        else:gpu=['--gpus','all' if len(indices)==8 else 'device=0']
    cmd=['docker','run','--rm','--pull','never','--network','none','--read-only','--cap-drop','ALL','--security-opt','no-new-privileges','--pids-limit','4096','--memory','480g' if a.mode=='train' else '128g','--shm-size','8g','--user',str(os.getuid())+':'+str(os.getgid()),'--tmpfs','/tmp:rw,exec,size=8g,mode=1777','--workdir','/tmp']
    for src,dst in mounts:cmd+=['--mount',f'type=bind,src={src},dst={dst},readonly']
    cmd+=['--mount',f'type=bind,src={output},dst=/output']
    env=dict(HOME='/tmp/home',HF_HOME='/tmp/hf',HF_DATASETS_CACHE='/tmp/datasets',HF_LEROBOT_HOME='/output/datasets',OPENPI_DATA_HOME='/tmp/openpi',XDG_CACHE_HOME='/tmp/cache',DOJO_TOKENIZER='/tokenizer/paligemma_tokenizer.model',DOJO_IMAGE=a.image,HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled',PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',XLA_PYTHON_CLIENT_PREALLOCATE='false',JAX_COMPILATION_CACHE_DIR='/output/jax-cache',JAX_PLATFORMS='cuda' if indices else 'cpu')
    for k,v in env.items():cmd+=['--env',k+'='+v]
    cmd+=gpu+[a.image,'python3','-I','-B','/repo/portable/pi05/entry.py',a.mode,'--steps',str(a.steps)]
    output.mkdir(parents=True)
    (output/'launch.json').write_text(json.dumps(dict(mode=a.mode,image=a.image,gpus=indices,network='none',inputs_readonly=True,host_python_packages=False),indent=2)+'\n')
    subprocess.run(cmd,check=True)

if __name__=='__main__':main()
