#!/usr/bin/env python3
"""HumanoidDojo isolated rendering/control acceptance launcher."""
import argparse,json,os,subprocess,sys
from pathlib import Path
B=Path(__file__).resolve().parent
if not sys.flags.isolated:raise SystemExit('Use python3 -I -B run.py ...')
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=['control','isaac','assets'],required=True);p.add_argument('--scenes',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--states',type=Path);p.add_argument('--isaac-environment',type=Path);p.add_argument('--gpu',type=int,default=0);a=p.parse_args()
scene=a.scenes.resolve(strict=True);out=a.output.absolute()
if out.exists() or out.is_symlink():p.error('Output must be new')
out=out.resolve();protected=[B,scene]+([a.states.resolve(strict=True)] if a.states else [])+([a.isaac_environment.resolve(strict=True)] if a.isaac_environment else [])
if any(out.is_relative_to(x) or x.is_relative_to(out) for x in protected):p.error('Output must be separate from all input directories')
if any(x.name.startswith('Dataset.v') for x in [out,*out.parents]):p.error('Output cannot be inside original dataset')
if a.mode=='isaac' and (a.states is None or a.isaac_environment is None):p.error('isaac requires --states and --isaac-environment')
if a.gpu<0:p.error('GPU index must be non-negative')
image=(B/'runtime'/('isaac-image.txt' if a.mode=='isaac' else 'control-image.txt')).read_text().strip()
if not image.startswith('sha256:') or len(image)!=71:p.error('Built image must be pinned by ID')
out.mkdir(parents=True)
(out/'request.json').write_text(json.dumps(dict(mode=a.mode,gpu=a.gpu)))
cmd=['/usr/bin/docker','--context','default','run','--rm','--pull','never','--network','none','--read-only','--cap-drop','ALL','--security-opt','no-new-privileges','--pids-limit','1024','--memory','24g','--cpus','6','--user',f'{os.getuid()}:{os.getgid()}','--tmpfs','/tmp:rw,exec,nosuid,size=8g,mode=1777','--tmpfs','/run:rw,nosuid,size=64m,mode=1777','--mount',f'type=bind,src={B},dst=/bundle,readonly','--mount',f'type=bind,src={scene},dst=/scenes,readonly','--mount',f'type=bind,src={out},dst=/output','--workdir','/tmp','--env','HOME=/tmp/home','--env','USER=humanoiddojo','--env','LOGNAME=humanoiddojo','--env','VK_ICD_FILENAMES=/bundle/runtime/nvidia-vulkan.json','--env','XDG_CACHE_HOME=/tmp/cache','--env','XDG_CONFIG_HOME=/tmp/config','--env','XDG_RUNTIME_DIR=/tmp/run','--env','__EGL_VENDOR_LIBRARY_FILENAMES=/bundle/runtime/nvidia-egl.json']
if a.mode!='assets':cmd+=['--gpus',f'device={a.gpu}']
else:cmd+=['--env','MUJOCO_GL=disable']
if a.isaac_environment:cmd+=['--mount',f'type=bind,src={a.isaac_environment.resolve()},dst=/opt/isaac,readonly']
if a.states:cmd+=['--mount',f'type=bind,src={a.states.resolve()},dst=/states,readonly']
cmd+=[image,'python','-I','-B','/bundle/bootstrap.py']
(out/'launch.json').write_text(json.dumps(dict(project='HumanoidDojo',mode=a.mode,image=image,network='none',root_readonly=True,inputs_readonly=True,python_isolated=True,gpu_requested=a.mode!='assets',gpu_index=a.gpu,hardware_driver='NVIDIA Container Toolkit supplied host driver; no host Python/packages mounted'),indent=2))
with (out/'container.log').open('w') as f:r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
(out/'exit.json').write_text(json.dumps(dict(exit_code=r.returncode)));print(json.dumps(dict(exit_code=r.returncode,output=str(out)),ensure_ascii=False));sys.exit(r.returncode)
