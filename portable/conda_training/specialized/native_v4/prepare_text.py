"""Explicit single-GPU FastWAM text-cache preparation using original text_assets."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent


def validate_cache(path):
    import torch
    payload=torch.load(path,map_location='cpu',weights_only=True)
    context,mask=payload['context'],payload['mask']
    if (not torch.is_tensor(context) or not torch.is_tensor(mask) or context.ndim!=2 or mask.ndim!=1
            or context.shape[0]!=128 or mask.shape[0]!=128 or context.shape[1]<=0
            or not torch.isfinite(context).all() or not torch.isfinite(mask).all()):
        raise ValueError('Invalid original FastWAM context/mask cache: '+str(path))
    return dict(context_shape=list(context.shape),mask_shape=list(mask.shape),
                context_dtype=str(context.dtype),mask_dtype=str(mask.dtype),finite=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite',choices=['dex','tac','real'],required=True)
    p.add_argument('--variant',choices=['fivefinger','gripper'],default='fivefinger')
    for name in ('env-prefix','legacy-root','prepared-data','text-cache','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--resource',action='append',default=[])
    p.add_argument('--gpu',type=int,required=True,help='One explicit physical GPU used only if missing original text embeddings need encoding')
    p.add_argument('--in-conda',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if not a.in_conda:
        prefix=a.env_prefix.resolve(strict=True)
        if not (prefix/'conda-meta').is_dir():raise ValueError('Select the FastWAM Conda prefix')
        env=dict(os.environ,PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1')
        for name in ('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV'):env.pop(name,None)
        subprocess.run([str(prefix/'bin/python'),'-I','-B',str(Path(__file__).resolve()),*sys.argv[1:],'--in-conda'],env=env,check=True);return
    if a.gpu<0:raise ValueError('Select an explicit nonnegative GPU index')
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines()
    devices={int(parts[0]):list(map(int,parts[1:])) for row in rows if (parts:=row.split(','))}
    if a.gpu not in devices or devices[a.gpu][0]>1024 or devices[a.gpu][1]>10:raise ValueError('Selected text-cache GPU is occupied; no process is stopped')
    spec=importlib.util.spec_from_file_location('native_fastwam_text_resources',HERE/'run.py')
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    if not a.text_cache.is_dir():raise ValueError('Create a separate explicit writable --text-cache directory first')
    resources=[*a.resource,'text_cache='+str(a.text_cache.resolve())]
    plan,env,_=runner.prepare('FastWAM',a.suite,a.variant,a.env_prefix,a.legacy_root,a.prepared_data,a.output,resources)
    for name in list(env):
        if name in ('RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','MASTER_ADDR','MASTER_PORT') or name.startswith(('TORCHELASTIC_','SLURM_')):
            env.pop(name,None)
    env['CUDA_VISIBLE_DEVICES']=str(a.gpu)
    cache=Path(plan['resources']['text_cache'])
    previous={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in cache.glob('*.pt')}
    command=[plan['python'],'-B',str(Path(plan['job'])/'fastwam/train.py'),'--group',plan['specification']['group'],
             '--output',plan['native_output'],'--steps','40000','--text-only']
    with (a.output/'text-preparation.log').open('w') as log:
        subprocess.run(command,env=env,cwd=Path(plan['job']).parents[1]/'models/FastWAM',stdout=log,stderr=subprocess.STDOUT,check=True)
    files={p.name:dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                      validation=validate_cache(p)) for p in sorted(cache.glob('*.pt'))}
    if not files:raise ValueError('Original text_assets did not create its cache')
    report=dict(passed=True,model='FastWAM',group=plan['specification']['group'],text_cache=str(cache),files=files,
                explicit_gpu=a.gpu,original_text_assets=True,optimizer_updates=0,policy_training_started=False,
                new_cache_files=sorted(set(files)-set(previous)),
                preexisting_cache_hashes_preserved=all(files[name]['sha256']==value for name,value in previous.items()),
                gpu_encoding_numerics_validated=False,data_resampled=False,source_manifest_sha256=plan['source_manifest_sha256'])
    runner.write(a.output/'text-cache-receipt.json',report)
    print(json.dumps(dict(passed=True,text_cache=str(cache),files=len(files),policy_training_started=False)))


if __name__=='__main__':main()
