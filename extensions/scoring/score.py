#!/usr/bin/env python3
"""Unified offline scoring launcher (Python standard library only on host)."""
import argparse,json,os,subprocess,sys
from pathlib import Path
B=Path(__file__).resolve().parent
if not sys.flags.isolated:raise SystemExit('Run python3 -I -B score.py ...')
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--suite',required=True,choices=['full40','fivefinger','verify'])
p.add_argument('--input',required=True,type=Path,help='Read-only input directory')
p.add_argument('--output',required=True,type=Path,help='New results directory')
p.add_argument('--scenes',type=Path,help='Frozen fivefinger CPU bundle; required for verify')
p.add_argument('--task',choices=['S01','S02','S03','S04']);p.add_argument('--trial',type=int);p.add_argument('--checkpoint')
a=p.parse_args();source=a.input.resolve(strict=True);out=a.output.absolute()
if not source.is_dir():p.error('Input must be a directory')
if a.suite=='fivefinger' and (a.task is None or a.trial not in range(20) or not a.checkpoint):p.error('fivefinger requires --task --trial 0..19 --checkpoint')
if a.suite=='verify' and a.scenes is None:p.error('verify requires --scenes')
if out.exists() or out.is_symlink():p.error('Output must be a new directory')
out=out.resolve()
for protected in [B,source]+([a.scenes.resolve(strict=True)] if a.scenes else []):
 if out.is_relative_to(protected) or protected.is_relative_to(out):p.error('Output must be separate from input, scene and code directories')
if any(x.name.startswith('Dataset.v') for x in [out,*out.parents]):p.error('Output cannot be inside original dataset')
image=(B/'runtime/image.txt').read_text().strip()
if not image.startswith('python@sha256:') or len(image.split(':')[-1])!=64:p.error('Image must be pinned')
out.mkdir(parents=True)
request=dict(suite=a.suite,task=a.task,trial=a.trial,checkpoint=a.checkpoint)
(out/'request.json').write_text(json.dumps(request))
cmd=['/usr/bin/docker','--context','default','run','--rm','--pull','never','--network','none','--read-only','--cap-drop','ALL','--security-opt','no-new-privileges','--pids-limit','256','--memory','8g','--cpus','4','--user',f'{os.getuid()}:{os.getgid()}','--tmpfs','/tmp:rw,exec,nosuid,size=2g,mode=1777','--mount',f'type=bind,src={B},dst=/bundle,readonly','--mount',f'type=bind,src={source},dst=/input,readonly','--mount',f'type=bind,src={out},dst=/output','--workdir','/tmp','--env','HOME=/tmp/home','--env','MUJOCO_GL=disable','--env','OPENBLAS_NUM_THREADS=1']
if a.scenes:cmd+=['--mount',f'type=bind,src={a.scenes.resolve()},dst=/scenes,readonly']
cmd+=[image,'python','-I','-B','/bundle/bootstrap.py']
(out/'launch.json').write_text(json.dumps(dict(image=image,network='none',root_readonly=True,inputs_readonly=True,gpu_requested=False,host_python_isolated=True),indent=2))
with (out/'container.log').open('w') as log:r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
(out/'exit.json').write_text(json.dumps(dict(exit_code=r.returncode)))
print(json.dumps(dict(exit_code=r.returncode,output=str(out)),ensure_ascii=False));sys.exit(r.returncode)
