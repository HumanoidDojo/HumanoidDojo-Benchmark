#!/usr/bin/env python3
"""Launch the bundled CPU acceptance in a pinned offline Docker container."""
import argparse,json,os,subprocess,sys
from pathlib import Path
B=Path(__file__).resolve().parent
if not sys.flags.isolated:raise SystemExit('Use /usr/bin/python3 -I -B validate.py --output NEW_DIRECTORY')
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
out=a.output.absolute()
if out.exists() or out.is_symlink():raise SystemExit('Output must be new; existing results are never overwritten')
out=out.resolve()
if out.is_relative_to(B) or B.is_relative_to(out):raise SystemExit('Output must be outside bundle')
if any(x.name.startswith('Dataset.v') for x in [out,*out.parents]):raise SystemExit('Output cannot be inside original dataset')
image=(B/'runtime/image.txt').read_text().strip()
if not image.startswith('python@sha256:') or len(image.split(':')[-1])!=64:raise SystemExit('Pinned image digest required')
out.mkdir(parents=True)
cmd=['/usr/bin/docker','--context','default','run','--rm','--pull','never','--network','none','--read-only','--cap-drop','ALL','--security-opt','no-new-privileges','--pids-limit','256','--memory','8g','--cpus','4','--user',f'{os.getuid()}:{os.getgid()}','--tmpfs','/tmp:rw,exec,nosuid,size=2g,mode=1777','--mount',f'type=bind,src={B},dst=/bundle,readonly','--mount',f'type=bind,src={out},dst=/output','--workdir','/tmp','--env','HOME=/tmp/home','--env','MUJOCO_GL=disable','--env','OPENBLAS_NUM_THREADS=1',image,'python','-I','-B','/bundle/bootstrap.py']
(out/'launch.json').write_text(json.dumps(dict(image=image,network='none',bundle_readonly=True,root_readonly=True,source_mounts=False,gpu_requested=False),indent=2)+'\n')
with (out/'container.log').open('w') as log:result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
(out/'exit.json').write_text(json.dumps(dict(exit_code=result.returncode))+'\n')
print(json.dumps(dict(exit_code=result.returncode,receipt=str(out/'verification.json')),ensure_ascii=False))
sys.exit(result.returncode)
