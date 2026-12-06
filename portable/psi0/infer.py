"""Explicit-resource launcher for the accepted Psi0 dependency-overlay inference."""
import argparse,json,os,re,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def main():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ['data','checkpoint','weights','clip','wheels','output']:p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--image',required=True);p.add_argument('--driver-bundle',type=Path);p.add_argument('--dry-run',action='store_true');a=p.parse_args()
 if not sys.flags.isolated or not sys.flags.dont_write_bytecode:p.error('Use python -I -B')
 if not re.fullmatch(r'(?:[^\s]+@)?sha256:[a-f0-9]{64}',a.image):p.error('Immutable image required')
 sys.path.insert(0,str(ROOT/'portable/xr1'));from run import checked_inputs,idle
 mounts,out=checked_inputs(ROOT,{k:getattr(a,k) for k in ['data','checkpoint','weights','clip','wheels']},a.output)
 if not a.dry_run:idle([0])
 gpu=['--gpus','device=0']
 if a.driver_bundle:
  sys.path.insert(0,str(ROOT/'portable/psi0'));from driver_bundle import docker_args
  gpu=docker_args(a.driver_bundle,[0])
 cmd=['docker','run','--rm','--pull','never','--network','none','--read-only',*gpu,'--cap-drop','ALL','--security-opt','no-new-privileges','--memory','48g','--pids-limit','512','--user',f'{os.getuid()}:{os.getgid()}','--shm-size','2g','--tmpfs','/tmp:rw,exec,nosuid,size=4g,mode=1777','--workdir','/tmp']
 for src,dst in mounts:cmd+=['--mount',f'type=bind,src={src},dst={dst},readonly']
 cmd+=['--mount',f'type=bind,src={out},dst=/output']
 for k,v in dict(HOME='/tmp/home',HF_HOME='/tmp/hf',XDG_CACHE_HOME='/tmp/cache',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',WANDB_MODE='offline',DOJO_IMAGE=a.image,OMP_NUM_THREADS='4').items():cmd+=['--env',k+'='+v]
 cmd+=[a.image,'python','-I','-B','/repo/portable/psi0/bootstrap_inference.py']
 if a.dry_run:print(json.dumps({'command':cmd,'predictions':3,'training_updates':0},indent=2));return 0
 out.mkdir(parents=True);(out/'launch.json').write_text(json.dumps({'command':cmd},indent=2)+'\n');return subprocess.run(cmd).returncode
if __name__=='__main__':raise SystemExit(main())
