"""HumanoidDojo full40 isolated rendering/control acceptance."""
import argparse,json,os,subprocess,sys
from pathlib import Path
if not sys.flags.isolated:raise SystemExit('Use python3 -I -B run.py')
B=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=['control','isaac','assets'],required=True);p.add_argument('--scenes',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--states',type=Path);p.add_argument('--isaac-environment',type=Path);p.add_argument('--gpu',type=int,default=0);p.add_argument('--tasks',nargs='+');a=p.parse_args()
scene=a.scenes.resolve(strict=True);out=a.output.absolute();inputs=[B,scene]
if a.mode=='isaac' and (a.states is None or a.isaac_environment is None):p.error('Isaac requires --states and --isaac-environment')
if a.gpu<0:p.error('GPU must be nonnegative')
for src in [a.states,a.isaac_environment]:
 if src:inputs.append(src.resolve(strict=True))
if out.exists() or out.is_symlink():p.error('Output must be a new directory')
out=out.resolve()
if any(out.is_relative_to(i) or i.is_relative_to(out) for i in inputs):p.error('Output must be separate from all inputs')
if any(part.startswith('Dataset.v') for part in out.parts):p.error('Output cannot be inside original dataset')
tasks=sorted(json.loads((B/'task-numbering.json').read_text())['public_to_runtime'])
if a.tasks and (len(set(a.tasks))!=len(a.tasks) or not set(a.tasks)<=set(tasks)):p.error('Expected unique public full40 task IDs')
image=(B/'runtime'/('isaac-image.txt' if a.mode=='isaac' else 'control-image.txt')).read_text().strip()
if len(image)!=71 or not image.startswith('sha256:'):p.error('Expected pinned image ID')
out.mkdir(parents=True);(out/'request.json').write_text(json.dumps(dict(mode=a.mode,tasks=a.tasks or tasks)))
cmd=['docker','--context','default','run','--rm','--pull','never','--network','none','--read-only','--cap-drop','ALL','--security-opt','no-new-privileges','--pids-limit','1024','--memory','24g','--cpus','6','--user',f'{os.getuid()}:{os.getgid()}','--tmpfs','/tmp:rw,exec,nosuid,size=8g,mode=1777','--tmpfs','/run:rw,nosuid,size=64m,mode=1777','--workdir','/tmp']
for key,value in dict(HOME='/tmp/home',USER='humanoiddojo',LOGNAME='humanoiddojo',VK_ICD_FILENAMES='/bundle/runtime/nvidia-vulkan.json',XDG_CACHE_HOME='/tmp/cache',XDG_CONFIG_HOME='/tmp/config',XDG_RUNTIME_DIR='/tmp/run',__EGL_VENDOR_LIBRARY_FILENAMES='/bundle/runtime/nvidia-egl.json',OPENBLAS_NUM_THREADS='1').items():cmd+=['--env',key+'='+value]
for src,dst in [(B,'/bundle'),(scene,'/scenes'),(out,'/output'),(a.states,'/states'),(a.isaac_environment,'/opt/isaac')]:
 if src:cmd+=['--mount',f'type=bind,src={src.resolve()},dst={dst}'+('' if dst=='/output' else ',readonly')]
if a.mode!='assets':cmd+=['--gpus',f'device={a.gpu}']
else:cmd+=['--env','MUJOCO_GL=disable']
cmd += [image,'python','-I','-B','/bundle/bootstrap.py']
(out/'launch.json').write_text(json.dumps(dict(project='HumanoidDojo',mode=a.mode,image=image,network='none',inputs_readonly=True,root_readonly=True,host_packages_mounted=False,command=cmd),indent=2))
with (out/'container.log').open('w') as f:r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
(out/'exit.json').write_text(json.dumps(dict(exit_code=r.returncode)));print(json.dumps(dict(exit_code=r.returncode,output=str(out)),ensure_ascii=False));sys.exit(r.returncode)
