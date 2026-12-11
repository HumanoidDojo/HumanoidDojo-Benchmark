"""Explicit added XR1/Psi0 point66 gripper recipe; original Wuji unchanged."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent;REPO=HERE.parents[3]


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def verify_raw(root,fps):
    directory=REPO/'datasets/v1.0';manifest=json.loads((directory/'manifest.json').read_text());inventory=directory/'files.json'
    if hashlib.sha256(inventory.read_bytes()).hexdigest()!=manifest['files_manifest_sha256']:raise ValueError('Official data inventory differs')
    rows=json.loads(inventory.read_text())['files'];selected={}
    for task in ('H05','I01','O03','R06'):
        prefix=f'Humanoid-Dex/gripper/{task}/{fps}hz/'
        current={name.removeprefix('Humanoid-Dex/gripper/'):row for name,row in rows.items() if name.startswith(prefix)}
        if not current:raise ValueError('Official gripper input manifest is absent')
        selected.update(current)
    for name,row in selected.items():
        path=root/name;value=hashlib.sha256()
        if not path.is_file() or path.stat().st_size!=row['bytes']:raise ValueError('Official gripper file size differs: '+str(path))
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(8*1024**2),b''):value.update(block)
        if value.hexdigest()!=row['sha256']:raise ValueError('Official gripper input SHA differs: '+str(path))
    return dict(mode='manifest',checksums_verified=True,files=len(selected))


def execute(a):
    prefix=a.env_prefix.resolve(strict=True);python=prefix/'bin/python';root=a.data.resolve(strict=True);output=a.output.resolve()
    if not (prefix/'conda-meta').is_dir() or not python.is_file():raise ValueError('Select an independently installed method Conda prefix')
    if Path(sys.prefix).resolve()!=prefix:raise ValueError('Prepare with the selected method Conda Python')
    resources={name:Path(path).resolve(strict=True) for name,path in json.loads(a.resources).items()}
    if output.exists() or any(output.is_relative_to(path) or path.is_relative_to(output) for path in [HERE,root,*resources.values()]):raise ValueError('Use a new private output disjoint from source/data/resources')
    fps=50 if a.model=='XR1' else 30
    verification=verify_raw(root,fps) if a.data_verification=='manifest' else dict(mode='structure',checksums_verified=False)
    output.mkdir(parents=True);write(output/'data-verification.json',verification)
    stop=getattr(a,'stop_after_updates',None)
    if stop is not None and (type(stop) is not int or not 0<stop<=40000):raise ValueError('stop-after-updates must be in1..40000')
    smoke=load('complete_point_episode_contract',HERE.parent/'postdit/smoke_context.py')
    selection=smoke.contract(root,fps,('H05','I01','O03','R06'))
    original=load('original_postdit_materializer',HERE.parent/'postdit/run.py')
    source=original.materialize(output,a.model,stop_after_updates=stop,smoke_selection=selection,smoke_variant='gripper')
    runtime=output/'runtime';runtime.mkdir()
    for path in HERE.glob('*.py'):
        if path.name!='run.py':shutil.copyfile(path,runtime/path.name)
    sys.path.insert(0,str(runtime));prepare=load('added_point_preparation',runtime/'prepare.py')
    template=HERE.parent/'postdit/source/overlay/configs'/('xr1_tactile_50hz.json' if a.model=='XR1' else 'psi0_tactile_30hz.json')
    cfg,data=prepare.prepare(root,fps,output,template,a.model,resources)
    if a.model=='XR1':
        folder=source/'overlay/xr1';(folder/'XR-1-Stage2').symlink_to(resources['weights'],target_is_directory=True)
        (folder/'pretrained').mkdir();(folder/'pretrained/paligemma-3b-pt-224').symlink_to(resources['tokenizer'],target_is_directory=True)
    env=dict(os.environ)
    for name in list(env):
        if name in ('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV','LD_PRELOAD','RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','MASTER_ADDR','MASTER_PORT') or name.startswith('TORCHELASTIC_'):env.pop(name,None)
    env.update(CONDA_PREFIX=str(prefix),PATH=str(prefix/'bin')+os.pathsep+env.get('PATH',''),PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',
        CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='offline',
        START_FORMAL_TRAINING='yes',DEX_RUN_STATUS_DIR=str(output),PSI_ROOT=str(REPO/'benchmark/sources/models/Psi0'))
    if getattr(a,'cuda_home',None):
        toolkit=a.cuda_home.resolve(strict=True)
        if not(toolkit/'bin/nvcc').is_file():raise ValueError('Explicit CUDA toolkit compiler is missing')
        env['CUDA_HOME']=str(toolkit)
    command=[str(python),'-B',str(runtime/'worker.py'),'--output',str(output),'--model',a.model,'--mode','cpu']
    write(output/'launch.json',dict(model=a.model,suite='Tac',variant='gripper',added_support=True,original_complete_gripper_baseline=False,
        env_prefix=str(prefix),resources={name:str(path) for name,path in resources.items()},data=data,formal_updates=40000,
        stop_after_updates=stop,expected_completed_updates=stop or 40000,
        original_wuji_sources_modified=False,original_main_workers_modified=False))
    with (output/'cpu-validation.log').open('w') as log:subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    if a.check_only:return
    if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():raise ValueError('Formal added recipe requires eight idle GPUs; no process is stopped')
    env['CUDA_VISIBLE_DEVICES']='0,1,2,3,4,5,6,7';command[2:2]=['-m','torch.distributed.run','--standalone','--nnodes=1','--nproc-per-node=8'];command[-1]='train'
    write(output/'training-command.json',dict(command=command,added_support=True,formal_updates=40000,stop_after_updates=stop))
    with (output/'training.log').open('w') as log:subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    actual=stop or 40000
    checkpoint=output/(f'train/checkpoint-{actual}' if a.model=='XR1' else f'train/checkpoints/ckpt_{actual}')
    if not checkpoint.is_dir():raise ValueError('Original trainer did not create its native final checkpoint')
    assets=load('saved_added_point_inference_assets',HERE.parent/'postdit/checkpoint_assets.py')
    assets.export(output,a.model,checkpoint,suite='Tac',variant='gripper',actual_step=actual)
    write(output/'checkpoint-manifest.json',dict(model=a.model,suite='Tac',variant='gripper',added_support=True,checkpoint=str(checkpoint),physical_action_dim=78,tactile_values=66,
        actual_completed_updates=actual,configured_target_updates=40000,evaluation_reload_validated=False))


def launch(a):
    if a.model not in ('XR1','Psi0') or a.suite!='Tac':raise ValueError('gripper-point explicitly adds XR1/Psi0 Tac gripper support only')
    if a.task or a.config or a.resume or a.steps not in (None,40000) or a.tactile=='off':raise ValueError('Added point recipe keeps explicit four-task tactile40000 configuration')
    if a.gpus and a.gpus!='0,1,2,3,4,5,6,7':raise ValueError('Formal point recipe uses original eight-GPU batch128')
    stop=getattr(a,'stop_after_updates',None)
    if stop is not None and (type(stop) is not int or not 0<stop<=40000):raise ValueError('stop-after-updates must be in1..40000')
    if stop is not None and (a.check_env or a.prepare_data):raise ValueError('Choose a formal early stop or a CPU-only check')
    project=a.project.resolve(strict=True);root=a.data or ((a.dataset_root or project/'data/dataset')/'Humanoid-Dex/gripper')
    prefix=(a.env_prefix or project/('envs/xr1' if a.model=='XR1' else 'envs/psi0')).resolve(strict=True)
    if a.output is None:raise ValueError('Specify a new private --output')
    resources=({'weights':project/'models/XR-1/XR-1-Stage2','tokenizer':project/'models/XR-1/pretrained/paligemma-3b-pt-224'} if a.model=='XR1' else
        {'weights':project/'models/Psi0/psi0/postpre.sonic1.0.unifolm.2609092156.40k','clip':project/'models/Psi0/assets/clip-vit-large-patch14'})
    for item in a.resource:
        name,separator,path=item.partition('=')
        if not separator or name not in resources:raise ValueError('Unknown point-recipe resource')
        resources[name]=Path(path)
    if a.dry_run:
        print(json.dumps(dict(model=a.model,suite='Tac',variant='gripper',added_support=True,original_complete_gripper_baseline=False,tactile_values=66,formal_updates=40000,training_started=False),indent=2));return
    command=[str(prefix/'bin/python'),'-I','-B',str(HERE/'run.py'),'--model',a.model,'--env-prefix',str(prefix),'--data',str(root),
        '--output',str(a.output),'--resources',json.dumps({name:str(path) for name,path in resources.items()}),'--data-verification',a.data_verification]
    if a.check_env or a.prepare_data:command.append('--check-only')
    if stop is not None:command.extend(['--stop-after-updates',str(stop)])
    if getattr(a,'cuda_home',None):command.extend(['--cuda-home',str(a.cuda_home)])
    result=subprocess.run(command)
    if result.returncode:raise ValueError('Added point recipe failed; inspect its new CPU/training logs')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',choices=['XR1','Psi0'],required=True)
    for name in ('env-prefix','data','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--resources',required=True);p.add_argument('--data-verification',choices=['manifest','structure'],default='manifest');p.add_argument('--check-only',action='store_true');p.add_argument('--stop-after-updates',type=int);p.add_argument('--cuda-home',type=Path);execute(p.parse_args())
