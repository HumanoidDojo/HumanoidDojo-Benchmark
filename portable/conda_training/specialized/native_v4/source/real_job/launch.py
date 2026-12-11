"""Explicit, isolated eight-GPU entry; validation never starts training."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from common import BASE,JOB,MODELS,GROUPS,specification,read,write,sha,now

FOLDERS={'FastWAM':'fastwam','XiaomiXR1':'xiaomi','pi05':'pi05','GR00T':'groot','BeijingXR1':'xr1'}


def command(spec,output,steps,resume=None,interval=5000):
    model=spec['model'];folder=FOLDERS[model]
    tail=[str(JOB/folder/'train.py'),'--group',spec['group'],'--output',str(output),'--steps',str(steps),'--checkpoint-every',str(interval)]
    if resume:tail+=['--resume',str(resume)]
    if model=='FastWAM':
        return [str(BASE/'models/FastWAM/.venv/bin/python'),'-B','-m','accelerate.commands.launch','--config_file',str(BASE/'models/FastWAM/scripts/accelerate_configs/accelerate_zero1_ds.yaml'),'--num_processes','8','--main_process_port','29795',*tail]
    if model=='pi05':return [str(BASE/'models/pi05/external/openpi/.venv/bin/python'),'-B',*tail]
    py=os.environ.get('XIAOMI_PYTHON',str(BASE/'models/Xiaomi-Robotics-1/runtime-python')) if model=='XiaomiXR1' else os.environ.get('GROOT_PYTHON',str(BASE/'models/XR-1/.venv/bin/python'))
    if model=='BeijingXR1':py=str(BASE/'models/XR-1/.venv/bin/python')
    return [py,'-B','-m','torch.distributed.run','--standalone','--nnodes=1','--nproc_per_node=8',*tail]


def environment(spec,output):
    env=dict(os.environ);model=spec['model'];folder=FOLDERS[model]
    for k in ['HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy','PSI_SMOKE','BENCHMARK_ONLY','TRAIN_STEPS','GLOBAL_BATCH_SIZE','RESUME_CKPT','PYTHONHOME']:env.pop(k,None)
    env.update(CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',WANDB_MODE='disabled',NO_ALBUMENTATIONS_UPDATE='1',MAX_LENGTH='20000',MLP_WORKER_NUM='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',DEX_GROUP=spec['group'])
    env['TMPDIR']=tempfile.mkdtemp(prefix='gb-v4-',dir='/tmp')
    for k,p in [('XDG_CACHE_HOME','cache'),('TORCH_EXTENSIONS_DIR','cache/torch_extensions'),('TRITON_CACHE_DIR','cache/triton'),('HF_DATASETS_CACHE','cache/hf_datasets')]:env[k]=str(output/p)
    runtime=BASE/'deps/a800_n1.7_20261105/ffmpeg6'
    env['LD_PRELOAD']=str(runtime/'lib/libstdc++.so.6')
    env['LD_LIBRARY_PATH']=str(runtime/'lib')+':'+env.get('LD_LIBRARY_PATH','')
    paths=[JOB/folder,JOB,JOB/'common']
    if model=='FastWAM':
        paths.extend([BASE/'models/FastWAM/src',BASE/'models/FastWAM'])
        env.update(DIFFSYNTH_SKIP_DOWNLOAD='true',DIFFSYNTH_MODEL_BASE_PATH=str(BASE/'models/FastWAM/checkpoints'))
    elif model=='XiaomiXR1':
        old=BASE/'jobs/xiaomi_xr1_oden50_40k_20261130/code/xr1'
        paths.extend([old,old/'scripts/data',JOB/'vendor'])
        env['HF_HOME']=env.get('GB_XIAOMI_HF','/gaozt-test1/projects/xr1_locomanilab/hf')
        env['CUDA_HOME']=env.get('GB_CUDA_HOME',str(BASE/'models/Xiaomi-Robotics-1/cuda-12.8'))
        env['PATH']=env['CUDA_HOME']+'/bin:'+env['PATH'];env['TORCH_CUDA_ARCH_LIST']='8.0+PTX'
    elif model=='GR00T':
        paths.extend([BASE/'jobs/oden_wuji104_newstore50_groot17_40k_20261129_8gpu/code',BASE/'Isaac-GR00T/.venv_shared_backup/lib/python3.12/site-packages'])
        env['HF_HUB_CACHE']=str(BASE/'models/hub')
    elif model=='BeijingXR1':
        paths.extend([JOB/'xr1/native',BASE/'models/XR-1/source'])
    else:
        repo=BASE/'models/pi05/external/openpi'
        if spec['tactile']:paths.insert(0,JOB/'reference'/spec['category']/'pi05/overlay')
        paths.extend([repo/'src',repo])
        env.update(XLA_PYTHON_CLIENT_PREALLOCATE='false',XLA_PYTHON_CLIENT_MEM_FRACTION='0.90',OPENPI_DATA_HOME=str(output/'cache/openpi'),JAX_COMPILATION_CACHE_DIR=str(JOB/'cache/jax'/spec['group']))
        env['LD_LIBRARY_PATH']='/usr/local/cuda-13.0/compat:'+env['LD_LIBRARY_PATH']
        token=output/'cache/openpi/big_vision/paligemma_tokenizer.model';token.parent.mkdir(parents=True,exist_ok=True)
        if not token.exists():shutil.copy2(BASE/'models/pi05/cache/big_vision/paligemma_tokenizer.model',token)
    env['PYTHONPATH']=':'.join(map(str,paths))
    return env


def resolve(spec,output,requested):
    if not requested:return None
    if requested!='auto':return Path(requested)
    if spec['model']=='XiaomiXR1':return Path(read(output/'checkpoints/latest.json')['path'])
    candidates=[]
    for p in output.glob('**/complete.json'):
        value=read(p)
        if value.get('passed') and 'step' in value:candidates.append((int(value['step']),p.parent))
    assert candidates,'No completed checkpoint to resume'
    return max(candidates,key=lambda x:x[0])[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',choices=MODELS,required=True);p.add_argument('--group',choices=GROUPS,required=True);p.add_argument('--queue-id',required=True);p.add_argument('--run-id',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int,default=40000);p.add_argument('--resume');p.add_argument('--checkpoint-every',type=int,default=5000)
    flags=p.add_mutually_exclusive_group(required=True);flags.add_argument('--check',action='store_true');flags.add_argument('--start',action='store_true');a=p.parse_args()
    spec=specification(a.model,a.group)
    from xiaomi_output_layout import check_export_destination
    check_export_destination(a.model,a.output,a.steps)
    from local_video_cache import seed as prepare_local_cache_fallback
    prepare_local_cache_fallback()
    if a.start:
        from local_video_cache import prepare_for_training
        prepare_for_training(spec)
    record=next(x for x in read(JOB/'queue/state.json')['jobs'] if x['id']==a.queue_id)
    assert record['run_id']==a.run_id and record['model']==a.model and record['group']==a.group
    ready=read(JOB/'validation/data_ready.json');assert ready['passed']
    assert ready['source_manifest_sha256']==sha(JOB/'source/input_manifest.json')
    view=read(Path(spec['view'])/'prepared.json')
    assert view['passed'] and view['episodes']==spec['episodes'] and view['state_dim']==spec['state'] and view['action_dim']==spec['action']
    source_root=Path(ready['source_root'])
    assert source_root==Path(spec['source_root']), (source_root,spec['source_root'])
    for name,value in read(JOB/'source/input_manifest.json').items():
        file=source_root/name
        assert file.is_file() and file.stat().st_size==value['bytes'],name
    resume=resolve(spec,a.output,a.resume)
    value=dict(specification=spec,queue_id=a.queue_id,run_id=a.run_id,command=command(spec,a.output,a.steps,resume,a.checkpoint_every),source_root=str(source_root),output=str(a.output),checked_at=now(),training_started=False)
    if a.check:print(json.dumps(value,indent=2));return
    assert 0<a.steps<=40000 and 0<a.checkpoint_every<=5000
    if not resume:assert not a.output.exists(),'Old output must be preserved'
    else:
        from checkpoint_support import validate_checkpoint
        meta=validate_checkpoint(resume)
        assert meta['global_batch']==spec['batch'] and meta['step']<a.steps
    occupied=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    assert not occupied,'GPUs occupied; do not terminate another task'
    gpus=subprocess.check_output(['nvidia-smi','--query-gpu=memory.total,memory.used','--format=csv,noheader,nounits'],text=True).splitlines()
    assert len(gpus)==8 and all(int(l.split(',')[0])>=75000 and int(l.split(',')[1])<1500 for l in gpus)
    assert shutil.disk_usage(a.output.parent if a.output.parent.exists() else JOB).free>500*1024**3,'Checkpoint reserve below 500 GiB'
    a.output.mkdir(parents=True,exist_ok=bool(resume))
    value['training_started']=True;write(a.output/'launch_config.json',value)
    env=environment(spec,a.output)
    if spec['model']=='FastWAM':
        subprocess.run([str(BASE/'models/FastWAM/.venv/bin/python'),'-B',str(JOB/'fastwam/train.py'),'--group',a.group,'--output',str(a.output),'--steps',str(a.steps),'--text-only'],env=env,check=True)
    child=subprocess.Popen(value['command'],env=env,cwd=BASE/'models/FastWAM' if spec['model']=='FastWAM' else JOB,start_new_session=True)
    write(a.output/'process.json',dict(pid=child.pid,started_at=now()))
    code=child.wait();write(a.output/'exit.json',dict(exit_code=code,target_steps=a.steps,finished_at=now()))
    if code:raise SystemExit(code)
    result=read(a.output/'result.json');assert result['passed'] and result['step']==a.steps


if __name__=='__main__':main()
