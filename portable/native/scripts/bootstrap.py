import sys,os,json,runpy,importlib.metadata
from pathlib import Path
model,mode=sys.argv[1:3]
paths={'groot':['/source','/packages'],'fastwam':['/source/src','/source','/python/lib/python3.11/site-packages'],'xiaomi':['/source','/packages','/packages-base','/python/lib/python3.11/site-packages']}[model]
sys.path[:0]=paths+['/scripts']
mounts={r.split()[4]:r.split()[5].split(',') for r in Path('/proc/self/mountinfo').read_text().splitlines()}
assert all('ro' in mounts[p] for p in ['/','/source','/data','/python','/scripts'])
assert sorted(x.name for x in Path('/sys/class/net').iterdir())==['lo']
assert not any(Path(p).exists() for p in ['/gaozt-test1','/pfs','/home/wbc'])
Path('/output/isolation.json').write_text(json.dumps(dict(network='none',inputs_readonly=True,source='/source',package_paths=paths,editable_hooks_disabled=True)))
import setuptools
import torch,transformers
versions={d.metadata['Name']:d.version for d in importlib.metadata.distributions()}
Path('/output/environment.json').write_text(json.dumps(versions,indent=2))
print('ENVIRONMENT',torch.__version__,transformers.__version__,'CUDA',torch.cuda.is_available(),torch.cuda.device_count(),flush=True)
if mode=='probe':
 module=__import__({'groot':'gr00t','fastwam':'fastwam','xiaomi':'mibot'}[model]);assert Path(module.__file__).resolve().is_relative_to('/source');print('SOURCE',module.__file__,flush=True)
elif model=='fastwam' and mode=='train' and 'LOCAL_RANK' not in os.environ:
    os.environ['ACCELERATE_USE_DEEPSPEED']='true'
    os.environ['ACCELERATE_DEEPSPEED_CONFIG_FILE']='/source/scripts/ds_configs/ds_zero1_config.json'
    sys.argv=['torchrun','--master_addr=127.0.0.1','--master_port=29539','--nnodes=1','--nproc_per_node='+str(torch.cuda.device_count()),'--no-python','/python/bin/python3.11','-I','-B','-S','/scripts/bootstrap.py',model,mode]
    runpy.run_module('torch.distributed.run',run_name='__main__')
else:runpy.run_path('/scripts/'+model+'.py',run_name='__main__')
