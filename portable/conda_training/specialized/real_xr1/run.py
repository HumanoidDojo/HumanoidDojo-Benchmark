"""Optional added Real XR1 state43 recipe; original native-v4 Real46 is separate."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[3]
TASKS=('drawer_pick_toy','kneel_pick_toy_to_basket','place_cushion_on_chair','throw_trash_long_dis')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()


def write(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def verify_raw(root):
    directory=REPO/'datasets/v1.0';manifest=json.loads((directory/'manifest.json').read_text())
    inventory=directory/'files.json'
    if sha(inventory)!=manifest['files_manifest_sha256']:raise ValueError('Pinned benchmark data manifest differs')
    prefix='Humanoid-Real/maching/'
    files={name.removeprefix(prefix):row for name,row in json.loads(inventory.read_text())['files'].items() if name.startswith(prefix)}
    if not files:raise ValueError('Original official Real data manifest is absent')
    for name,row in files.items():
        relative=Path(name)
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe original dataset path')
        path=root/relative
        if not path.is_file() or path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']:
            raise ValueError('Official Real input checksum differs: '+str(path))
    return dict(mode='manifest',checksums_verified=True,files=len(files),inventory_sha256=sha(inventory))


def execute(prefix,data,weights,tokenizer,output,check_only,verification):
    prefix,data,weights,tokenizer=[path.resolve(strict=True) for path in (prefix,data,weights,tokenizer)]
    python=prefix/'bin/python'
    if not python.is_file() or not (prefix/'conda-meta').is_dir():raise ValueError('Select the independently installed XR1 Conda prefix')
    version=json.loads(subprocess.check_output([str(python),'-I','-c','import json,sys;print(json.dumps(list(sys.version_info[:2])))'],text=True))
    if version!=list(sys.version_info[:2]):raise ValueError('Prepare the private overlay with the selected XR1 Conda Python')
    output=output.resolve()
    if output.exists() or any(output.is_relative_to(p) or p.is_relative_to(output) for p in (HERE,data,weights,tokenizer)):
        raise ValueError('Use a new private output disjoint from source, data and resources')
    sources=[data/task/'30hz' for task in TASKS]
    for path in sources:
        info=json.loads((path/'meta/info.json').read_text())
        if info['fps']!=30 or info['total_episodes']!=50 or info['features']['observation.state']['shape']!=[46] or info['features']['action']['shape']!=[78]:
            raise ValueError('Added Real XR1 uses official four-task30Hz/state46/action78 raw recordings of50episodes each')
    checked=verify_raw(data) if verification=='manifest' else dict(mode='structure',checksums_verified=False)
    output.mkdir(parents=True);write(output/'data-verification.json',checked)
    spec=importlib.util.spec_from_file_location('real_xr1_frozen_materializer',REPO/'portable/xr1/prepare.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    frozen=helper.prepare(REPO,output/'frozen-xr1')
    runtime=output/'runtime';runtime.mkdir()
    for name in ('h01_data.py','worker.py'):shutil.copyfile(HERE/name,runtime/name)
    cfg=dict(support_status='added_real_xr1_recipe_no_original_complete_baseline',output_dir=str(output/'train'),
       gpus=list(range(8)),steps=40000,save_steps=40000,smoke_steps=0,seed=292285,
       effective_batch_size=128,per_gpu_batch_size=16,gradient_accumulation_steps=1,data_workers=4,
       learning_rate=1e-4,initial_checkpoint=str(weights),resume_checkpoint=None,preserve_normalization=True,
       action_horizon=30,data=dict(datasets=[dict(dataset_path=str(path)) for path in sources]),
       recipe_provenance=dict(from_original_scaffold=['fps30','horizon30','seed field292285','eight GPUs','batch128','lr1e-4','40000 updates'],
           added_choices=['public200episodes instead of unenabled original160 recipe','state43 body29 plus thumb-first virtual14; omit gravity3 by explicit joint names',
                          'original XR1 population mean/std over selected Real rows','original XR1 full optimizer/RNG/native checkpoint layout'],
           baseline_equivalence_claim=False,same_state43_recipe_baseline=False,original_native_v4_real46_baseline_exists=True))
    config=output/'native-config.json';write(config,cfg)
    env=dict(os.environ)
    for name in list(env):
        if name in ('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV','LD_PRELOAD','RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','MASTER_ADDR','MASTER_PORT') or name.startswith(('TORCHELASTIC_','SLURM_')):
            env.pop(name,None)
    env.update(CONDA_PREFIX=str(prefix),PATH=str(prefix/'bin')+os.pathsep+env.get('PATH',''),
       PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',
       HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled')
    command=[str(python),'-B',str(runtime/'worker.py'),'--config',str(config),'--frozen',str(frozen),
             '--weights',str(weights),'--tokenizer',str(tokenizer),'--mode','cpu']
    write(output/'cpu-command.json',dict(command=command,gpu_used=False))
    with (output/'cpu-validation.log').open('w') as log:
        subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    if check_only:return
    if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():
        raise ValueError('Added XR1 full-batch recipe needs eight idle GPUs; no process is stopped')
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.total,memory.used','--format=csv,noheader,nounits'],text=True).splitlines()
    devices={int(x[0]):list(map(int,x[1:])) for row in rows if (x:=row.split(','))}
    if any(i not in devices or devices[i][0]-devices[i][1]<64000 or devices[i][1]>1024 for i in range(8)):
        raise ValueError('Original XR1 full-model algorithm requires eight GPUs with64GB free each')
    env['CUDA_VISIBLE_DEVICES']='0,1,2,3,4,5,6,7'
    command[2:2]=['-m','torch.distributed.run','--standalone','--nnodes=1','--nproc-per-node=8']
    command[-1]='train'
    write(output/'training-command.json',dict(command=command,added_support=True,baseline_equivalence_claim=False))
    with (output/'training.log').open('w') as log:
        subprocess.run(command,env=env,cwd=frozen/'source',stdout=log,stderr=subprocess.STDOUT,check=True)
    checkpoint=output/'train/checkpoint-40000'
    if not (checkpoint/'pretrained_model/model.safetensors').is_file():raise ValueError('Original XR1 save routine did not produce its expected native checkpoint')
    write(output/'checkpoint-manifest.json',dict(model='XR1',suite='Real',added_support=True,checkpoint=str(checkpoint),
          state_dim=43,physical_action_dim=78,fps=30,horizon=30,hardware_connected=False,scoring=False,evaluation_reload_validated=False))


def launch(args):
    if args.model!='XR1' or args.suite!='Real':raise ValueError('real-xr1 is explicitly added XR1 Real support only')
    if args.steps not in (None,40000) or args.resume or args.task or args.config or args.tactile:
        raise ValueError('Added Real XR1 currently exposes its explicit fresh40000/four-task recipe only')
    if args.gpus and args.gpus!='0,1,2,3,4,5,6,7':raise ValueError('Added full-batch Real XR1 currently selects eight GPUs0..7')
    project=args.project.resolve(strict=True)
    root=args.data or args.dataset_root
    if root is None or args.output is None:raise ValueError('Specify --data as the four-task Real root and a new --output')
    prefix=(args.env_prefix or project/'envs/xr1').resolve(strict=True)
    resources=dict(weights=project/'models/XR-1/XR-1-Stage2',tokenizer=project/'models/XR-1/pretrained/paligemma-3b-pt-224')
    for item in args.resource:
        name,separator,path=item.partition('=')
        if not separator or name not in resources:raise ValueError('Use --resource weights|tokenizer=/absolute/path')
        resources[name]=Path(path)
    if args.dry_run:
        print(json.dumps(dict(model='XR1',suite='Real',added_support=True,same_state43_recipe_baseline=False,original_native_v4_real46_baseline_exists=True,
            state_dim=43,action_dim=78,horizon=30,fps=30,steps=40000,seed=292285,data=str(root),training_started=False),indent=2));return
    command=[str(prefix/'bin/python'),'-I','-B',str(HERE/'run.py'),'--env-prefix',str(prefix),'--data',str(root),
        '--weights',str(resources['weights']),'--tokenizer',str(resources['tokenizer']),'--output',str(args.output),
        '--data-verification',args.data_verification]
    if args.check_env or args.prepare_data:command.append('--check-only')
    result=subprocess.run(command)
    if result.returncode:raise ValueError('Added Real XR1 validation/worker failed; inspect its new output logs')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('env-prefix','data','weights','tokenizer','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--data-verification',choices=['manifest','structure'],default='manifest')
    parser.add_argument('--check-only',action='store_true')
    a=parser.parse_args();execute(a.env_prefix,a.data,a.weights,a.tokenizer,a.output,a.check_only,a.data_verification)
