"""Dispatch explicitly selected model training or inference without host fallback."""
import argparse,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['train','infer']);p.add_argument('model',choices=['Psi0','XR1','pi05','FastWAM','XiaomiXR1','GR00T']);p.add_argument('arguments',nargs=argparse.REMAINDER);a=p.parse_args();forward=a.arguments
 if forward[:1]==['--']:forward=forward[1:]
 if any(x=='--repo' or x.startswith('--repo=') for x in forward):p.error('Repository is selected by the top-level CLI')
 if a.mode=='train':
  return subprocess.run([sys.executable,'-B',str(ROOT/'portable/conda_training/run.py'),a.model,*forward]).returncode
 mode='reload'
 if a.model=='Psi0':cmd=[ROOT/'portable/psi0/infer.py']
 elif a.model in ['XR1','pi05']:
  cmd=[ROOT/'portable'/('xr1' if a.model=='XR1' else 'pi05')/'run.py',mode,'--repo',ROOT]
 else:cmd=[ROOT/'portable/native/run.py',{'FastWAM':'fastwam','XiaomiXR1':'xiaomi','GR00T':'groot'}[a.model],mode]
 return subprocess.run([sys.executable,'-I','-B',*map(str,cmd),*forward]).returncode
if __name__=='__main__':raise SystemExit(main())
