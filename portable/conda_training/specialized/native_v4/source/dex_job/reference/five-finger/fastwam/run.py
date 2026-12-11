from pathlib import Path
import json,os,subprocess,sys
J=Path(__file__).resolve().parent;ROOT=Path('/gaozt-test1/guoerxin/guobench');R=ROOT/'models/FastWAM'
for name in ('cache','tmp','result'):(J/name).mkdir(exist_ok=True)
data_only='--data-only' in sys.argv
env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',WANDB_MODE='disabled',
    PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
    TOKENIZERS_PARALLELISM='false',HF_DATASETS_CACHE=str(J/'cache/hf_datasets'),TORCH_EXTENSIONS_DIR=str(J/'cache/torch_extensions'),
    XDG_CACHE_HOME=str(J/'cache'),TMPDIR=str(J/'tmp'),CUDA_VISIBLE_DEVICES='' if data_only else os.environ.get('CUDA_VISIBLE_DEVICES','0,1,2,3,4,5,6,7'),
    PYTHONPATH=':'.join(map(str,[J,J.parent/'common',R/'src',R])),PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
    DIFFSYNTH_SKIP_DOWNLOAD='true',DIFFSYNTH_MODEL_BASE_PATH=str(R/'checkpoints'))
for key in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy'):env.pop(key,None)
py=str(R/'.venv/bin/python')
if data_only:cmd=[py,'-B',str(J/'smoke.py'),'--data-only']
else:cmd=[py,'-B','-m','accelerate.commands.launch','--config_file',str(R/'scripts/accelerate_configs/accelerate_zero1_ds.yaml'),'--num_processes','8','--main_process_port','57723',str(J/'smoke.py')]
name='data_probe' if data_only else 'train'
with (J/f'{name}.log').open('w') as log:p=subprocess.run(cmd,env=env,cwd=R,stdout=log,stderr=subprocess.STDOUT)
(J/f'{name}_exit.json').write_text(json.dumps(dict(exit_code=p.returncode))+'\n')
print(name,p.returncode,flush=True);sys.exit(p.returncode)
