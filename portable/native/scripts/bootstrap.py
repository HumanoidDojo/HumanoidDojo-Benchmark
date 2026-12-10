import sys,os,json,runpy,importlib.metadata
from pathlib import Path
model,mode=sys.argv[1:3]
if mode not in {'probe', 'convert', 'reload'}:
    raise SystemExit('Container training was removed; use python tools/train.py MODEL')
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
else:runpy.run_path('/scripts/'+model+'.py',run_name='__main__')
