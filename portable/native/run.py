"""Legacy inference/probe wrapper. Training uses the Conda adapter in tools/train.py."""
import argparse,hashlib,json,os,re,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
COMMON={'python':'/python','cuda':'/cuda','ffmpeg':'/ffmpeg','data':'/data'}
EXTRA={'groot':{'packages':'/packages','weights':'/weights','cosmos':'/nvidia/Cosmos-Reason2-2B'},'fastwam':{'foundation':'/foundation','action_weights':'/action-weights','text_cache':'/text-cache'},'xiaomi':{'packages':'/packages','packages_base':'/packages-base','weights':'/weights','adam':'/adam','qwen':'/qwen'}}
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('model',choices=EXTRA);p.add_argument('mode',choices=['probe','convert','reload']);p.add_argument('--bindings',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--image',required=True);p.add_argument('--gpus',default='0');p.add_argument('--driver-bundle',type=Path);p.add_argument('--dry-run',action='store_true');a=p.parse_args()
 if not sys.flags.isolated or not sys.flags.dont_write_bytecode:p.error('Use python -I -B')
 if a.model=='groot' and a.mode=='convert':p.error('GR00T data preparation is part of reload; standalone convert is not supported')
 if not re.fullmatch(r'(?:[^\s]+@)?sha256:[a-f0-9]{64}',a.image):p.error('Immutable image identity required')
 b=json.loads(a.bindings.read_text());targets={**COMMON,**EXTRA[a.model]}
 if a.mode=='reload':targets['checkpoint']='/checkpoint'
 mounts=[(ROOT/'portable/native/sources'/(a.model+'-source'),'/source'),(ROOT/'portable/native/scripts','/scripts')]
 for key,dst in targets.items():
  if key not in b:p.error('Missing explicit binding: '+key)
  src=Path(b[key])
  if not src.is_absolute() or not src.is_dir():p.error('Binding must be an existing absolute directory: '+key)
  mounts.append((src.resolve(),dst))
 out=a.output.resolve()
 if out.exists() or not a.output.is_absolute():p.error('New absolute output directory required')
 for src,_ in mounts:
  if out.is_relative_to(src) or src.is_relative_to(out) or ',' in str(src):p.error('Unsafe or overlapping input/output paths')
  if any(x.name.startswith('Dataset.v') and out.is_relative_to(x) for x in src.parents):p.error('Output must not be in source dataset')
 # The archive identity is checked before executing any model code.
 manifest=json.loads((ROOT/'portable/native/sources'/(a.model+'-source.json')).read_text())
 source=mounts[0][0]
 expected={r['path']:r for r in manifest['files']}
 actual={str(q.relative_to(source)) for q in source.rglob('*') if q.is_file()}
 if actual!=set(expected):p.error('Source file set differs')
 for rel,row in expected.items():
  q=source/rel
  if q.is_symlink() or hashlib.sha256(q.read_bytes()).hexdigest()!=row['sha256']:p.error('Source identity differs: '+rel)
 cmd=['docker','run','--rm','--pull','never','--network','none','--read-only','--cap-drop','ALL','--security-opt','no-new-privileges','--memory','480g','--pids-limit','4096','--shm-size','8g','--tmpfs','/tmp:rw,exec,size=8g,mode=1777','--workdir','/output']
 for src,dst in mounts:cmd+=['--mount',f'type=bind,src={src},dst={dst},readonly']
 cmd+=['--mount',f'type=bind,src={out},dst=/output']
 env=dict(CUDA_HOME='/cuda',NCCL_SOCKET_IFNAME='lo',GLOO_SOCKET_IFNAME='lo',NCCL_IB_DISABLE='1',HOME='/tmp/home',PATH='/python/bin:/cuda/bin:/ffmpeg/bin:/usr/bin:/bin',HF_HOME='/tmp/hf',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',XDG_CACHE_HOME='/output/cache',HF_DATASETS_CACHE='/output/cache/datasets',TORCH_EXTENSIONS_DIR='/output/cache/extensions',DIFFSYNTH_SKIP_DOWNLOAD='true',NO_ALBUMENTATIONS_UPDATE='1',SETUPTOOLS_USE_DISTUTILS='local',LD_LIBRARY_PATH='/ffmpeg/lib:/dojo-driver/lib:/python/lib',LD_PRELOAD='/ffmpeg/lib/libstdc++.so.6')
 ids=[] if a.mode in ['convert','probe'] else [int(v) for v in a.gpus.split(',')]
 if ids and not a.dry_run:
  sys.path.insert(0,str(ROOT/'portable/xr1'));from run import idle
  idle(ids)
 if ids:
  if a.driver_bundle:
   sys.path.insert(0,str(ROOT/'portable/psi0'));from driver_bundle import docker_args
   cmd+=docker_args(a.driver_bundle,ids)
  else:cmd+=['--gpus','"device='+','.join(map(str,ids))+'"']
  if not a.dry_run:
   lines=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True).splitlines();uuids={int(x.split(',')[0]):x.split(',')[1].strip() for x in lines};env['CUDA_VISIBLE_DEVICES']=','.join(uuids[i] for i in ids)
 else:env['CUDA_VISIBLE_DEVICES']=''
 for k,v in env.items():cmd+=['--env',k+'='+v]
 cmd+=[a.image,'/python/bin/python3.12' if a.model=='groot' else '/python/bin/python3.11','-I','-B','-S','/scripts/bootstrap.py',a.model,a.mode]
 receipt=dict(model=a.model,mode=a.mode,scope='legacy inference/probe; training is available through tools/train.py',network='none',inputs_readonly=True,environment_reused=True,command=cmd)
 if a.dry_run:print(json.dumps(receipt,indent=2));return 0
 out.mkdir(parents=True);(out/'launch.json').write_text(json.dumps(receipt,indent=2)+'\n');result=subprocess.run(cmd);(out/'exit.json').write_text(json.dumps(dict(exit_code=result.returncode))+'\n');return result.returncode
if __name__=='__main__':
 try:raise SystemExit(main())
 except (ValueError,OSError,KeyError) as e:print('ERROR: '+str(e),file=sys.stderr);raise SystemExit(2)
