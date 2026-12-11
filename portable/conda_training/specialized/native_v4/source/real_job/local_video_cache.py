"""Per-host byte-identical video delivery; original cache objects remain the fallback."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,time,uuid
BASE=Path('/gaozt-test1/guoerxin/guobench')
JOB=BASE/'jobs/dex_bench2dex_v4_16runs_20261205'
REGISTRY=JOB/'validation/runtime_optimization_20261205/local_video_registry.json'
LOCAL=Path('/dev/shm/guobench-v4-video-v1')
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 t=p.with_name('.'+p.name+'.'+uuid.uuid4().hex);t.write_text(json.dumps(v,indent=2));os.replace(t,p)
def registry():
 d=json.loads(REGISTRY.read_text());assert d['schema']==1
 return d
def seed():
 if str(BASE.resolve()).startswith('/pfs/'):return {'disabled':'Baidu uses its separate PFS view'}
 d=registry();objects=LOCAL/'objects';objects.mkdir(parents=True,exist_ok=True)
 for row in d['objects']:
  p=objects/row['key']
  if p.is_symlink() or p.is_file():continue
  source=Path(row['source_shared'])
  t=p.with_name('.'+p.name+'.'+uuid.uuid4().hex);t.symlink_to(source);os.replace(t,p)
 for row in d.get('arrays',[]):
  p=LOCAL/'arrays'/row['key'];p.parent.mkdir(parents=True,exist_ok=True)
  if p.is_symlink() or p.is_file():continue
  t=p.with_name('.'+p.name+'.'+uuid.uuid4().hex);t.symlink_to(row['source_shared']);os.replace(t,p)
 proof=dict(ready=True,arrays=len(d.get('arrays',[])),objects=len(d['objects']),registry_sha256=hashlib.sha256(REGISTRY.read_bytes()).hexdigest(),unix=time.time())
 write(LOCAL/'fallback_ready.json',proof)
 return proof
def populate(view,port,rate_mib=64):
 seed();os.nice(10)
 d=registry();videos=[dict(x,kind='objects') for x in d['objects'] if view in x['views']]
 assert len(videos)==200,(view,len(videos))
 rows=[dict(x,kind='arrays') for x in d.get('arrays',[]) if view in x['views']]+videos
 report=LOCAL/('status_'+str(port)+'.json')
 completed=0;copied_bytes=0;started=time.monotonic();budget=64*1024**3
 total=sum(x['bytes'] for x in rows);assert total<=budget
 for row in rows:
  target=LOCAL/row['kind']/row['key'];source=Path(row['source_shared'])
  if not target.is_symlink() and target.is_file():
   assert target.stat().st_size==row['bytes'];completed+=1;continue
  free=shutil.disk_usage(LOCAL).free
  if free<500*1024**3+row['bytes']:raise RuntimeError('Reserve 500 GiB of shared memory for training checkpoints')
  temp=target.with_name('.copy-'+str(os.getpid())+'-'+uuid.uuid4().hex)
  digest=hashlib.sha256();count=0;copy_start=time.monotonic()
  try:
   with source.open('rb') as src,temp.open('xb') as dst:
    while True:
     chunk=src.read(4*1024**2)
     if not chunk:break
     dst.write(chunk);digest.update(chunk);count+=len(chunk)
     delay=count/(rate_mib*1024**2)-(time.monotonic()-copy_start)
     if delay>0:time.sleep(min(delay,0.1))
   assert count==row['bytes'] and digest.hexdigest()==row['sha256'],row['key']
   shutil.copystat(source,temp);os.chmod(temp,0o644);os.replace(temp,target)
  finally:
   if temp.exists():temp.unlink()
  completed+=1;copied_bytes+=count
  if completed%5==0 or completed==len(rows):
   write(report,dict(phase='ready' if completed==len(rows) else 'copying',port=port,view=view,ready=completed,total=len(rows),copied_bytes=copied_bytes,elapsed_seconds=time.monotonic()-started,method='byte-identical copy with streaming SHA256; no frame decoding',unix=time.time()))
 print('LOCAL_VIDEO_READY',view,completed,flush=True)

def _reuse_verified_real_fastwam_cache(spec):
 if spec.get('model') != 'FastWAM' or spec.get('group') != 'real_robot':
  return False
 root=Path('/dev/shm/guobench-real-opt-20261205/utvideo_29100')
 def digest(p):
  sha=hashlib.sha256()
  with p.open('rb') as f:
   for chunk in iter(lambda:f.read(8*1024**2),b''):sha.update(chunk)
  return sha.hexdigest()
 try:
  adopted=json.loads((root/'adopted.json').read_text())
  if not adopted.get('active'):return False
  source=BASE/'jobs/real_priority_3models_20261205/source/input_manifest.json'
  if digest(source)!=adopted['source_input_manifest_sha256'] or digest(REGISTRY)!=adopted['source_registry_sha256']:return False
  if digest(root/'manifest.json')!=adopted['cache_manifest_sha256']:return False
  manifest=json.loads((root/'manifest.json').read_text())
  if not manifest.get('passed') or len(manifest['entries'])!=200:return False
  for row in manifest['entries'].values():
   target=Path(row['source']);cache=Path(row['cache'])
   if not target.is_symlink() or target.resolve()!=cache.resolve():return False
   if cache.stat().st_size!=row['cache_bytes'] or digest(cache)!=row['cache_sha256']:return False
  return True
 except (OSError,KeyError,ValueError):
  return False

def prepare_for_training(spec):
 """Apply only a measured input-delivery policy; never changes a model tensor."""
 seed()
 if str(BASE.resolve()).startswith('/pfs/'):return
 policy_path=JOB/'optimization/local_io_policy.json'
 if not policy_path.exists():return
 policy=json.loads(policy_path.read_text())
 rule=policy.get('rules',{}).get(spec['model']+'/'+spec['group'],{})
 if not rule.get('approved'):return
 if _reuse_verified_real_fastwam_cache(spec):return
 view=Path(spec['view']).name;d=registry()
 targets=[LOCAL/'objects'/x['key'] for x in d['objects'] if view in x['views']]
 targets += [LOCAL/'arrays'/x['key'] for x in d.get('arrays',[]) if view in x['views']]
 if all(p.is_file() and not p.is_symlink() for p in targets):return
 import subprocess,sys
 subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'populate','--view',view,'--port','startup-'+str(os.getpid())],check=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['seed','populate']);p.add_argument('--view');p.add_argument('--port');a=p.parse_args()
 if a.action=='seed':print(json.dumps(seed()))
 else:populate(a.view,a.port)
