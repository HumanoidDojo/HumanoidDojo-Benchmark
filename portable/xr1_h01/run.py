"""Run one XR-1 H01/01 episode (maximum 180 scored seconds), then stop all workers."""
import argparse,hashlib,importlib.util,json,os,signal,subprocess,time
from pathlib import Path
from datetime import datetime,timezone

def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--checkpoint',type=Path,help='Directory containing pretrained_model and data_features.json (required unless --preflight-only)');p.add_argument('--isaac-python',type=Path,help='Host Isaac Sim Python 3.11 executable (required unless --preflight-only)');p.add_argument('--policy-image',default='humanoiddojo-xr1-h01-policy:741-v1');p.add_argument('--sim-image',default='humanoiddojo-xr1-h01-sim:741-v1');p.add_argument('--driver-bundle',type=Path);p.add_argument('--preflight-only',action='store_true');p.add_argument('--allow-custom-checkpoint',action='store_true',help='Allow a user-trained XR-1 checkpoint without matching the archived reference SHA-256');args=p.parse_args()
 if not args.preflight_only:
  if args.checkpoint is None:p.error('--checkpoint is required unless --preflight-only is set')
  if args.isaac_python is None:p.error('--isaac-python is required unless --preflight-only is set')
 root=args.workspace.resolve();checkpoint=args.checkpoint.resolve() if args.checkpoint else None;here=Path(__file__).resolve().parent;repo=here.parents[1]
 identity=json.loads((here/'release.json').read_text());installed=json.loads((root/'INSTALL.json').read_text())
 if installed['scene_sha256']!=identity['scene']['sha256']:raise ValueError('Install matching release first')
 verified_checkpoint_files=[]
 if checkpoint is not None:
  for row in identity['checkpoint']['files']:
   fp=checkpoint/row['path']
   if not fp.is_file():raise FileNotFoundError('Missing checkpoint file: '+row['path'])
   actual_sha=digest(fp)
   if not args.allow_custom_checkpoint and actual_sha!=row['sha256']:raise ValueError('Checkpoint file mismatch (pass --allow-custom-checkpoint for user-trained weights): '+row['path'])
   verified_checkpoint_files.append({'path':row['path'],'bytes':fp.stat().st_size,'sha256':actual_sha})
 inspected_images=[('sim',args.sim_image)] if args.preflight_only else [('policy',args.policy_image),('sim',args.sim_image)]
 image_ids={kind:subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',tag],text=True).strip() for kind,tag in inspected_images}
 active=root/'runtime/xr1-741/active';dep=root/'runtime/xr1-741/deployment';stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');run=root/'runs'/stamp;run.mkdir(parents=True);exchange=run/'exchange';exchange.mkdir()
 names={k:'dojo-h01-'+k+'-'+stamp.lower() for k in ['policy','sim']}
 def command(kind,entry=None):
  cmd=['docker','run','--rm','--pull','never','--name',names[kind],'--network','none','--read-only','--cap-drop','ALL','--security-opt','no-new-privileges','--user',f'{os.getuid()}:{os.getgid()}','--cpus','8','--memory','48g' if kind=='policy' else '16g','--pids-limit','512','--tmpfs','/tmp:rw,exec,nosuid,size=2g,mode=1777','--env','HOME=/tmp','--env','OMP_NUM_THREADS=4']
  mounts=[(root,root,True),(run,run,False),(exchange,Path('/exchange'),False),(root/'runtime/xr1-741/preflight',root/'runtime/xr1-741/preflight',False)]
  if kind=='policy':
   if args.driver_bundle:
    spec=importlib.util.spec_from_file_location('driver',repo/'portable/psi0/driver_bundle.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);cmd+=mod.docker_args(args.driver_bundle.resolve(),[0])
   else:cmd+=['--gpus','device=0']
   mounts += [(root/'runtime/xr1-assets',Path('/xr'),True),(checkpoint,Path('/checkpoint'),True)];img=args.policy_image;entry=entry or [str(dep/'policy_server.py')]
  else:
   cmd+=['--env','MUJOCO_GL=disable','--env','GUOBENCH_RENDER_SOCKET=/exchange/figure.sock'];img=args.sim_image;entry=entry or [str(dep/'collect_entry.py'),'--root',str(root),'--run',str(run)]
  for src,dst,ro in mounts:cmd+=['--mount',f'type=bind,src={src},dst={dst}'+(',readonly' if ro else '')]
  return cmd+[img,'python','-I','-B',*entry]
 # Recreate the archived common start before any inference is allowed.
 def interrupt(signum,frame):raise KeyboardInterrupt('Run interrupted')
 signal.signal(signal.SIGTERM,interrupt)
 try:subprocess.run(command('sim',[str(dep/'preflight.py'),'--root',str(root)]),check=True,timeout=240)
 finally:subprocess.run(['docker','stop','--time','10',names['sim']],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=30)
 pre=json.loads((root/'runtime/xr1-741/preflight/check.json').read_text())
 if pre['model_diffs'] or pre['diffs']['data_qpos']['max_abs'] or pre['diffs']['data_qvel']['max_abs']:raise ValueError('Frozen start does not reproduce')
 if args.preflight_only:return
 # Keep the venv executable path: resolving its symlink selects the base environment.
 renderer=[str(args.isaac_python.absolute()),'-I','-B',str(active/'releases/outcome_compact_v2_20261202/figure_renderer_optimized.py'),'--socket',str(exchange/'figure.sock'),'--output',str(run/'renderer'),'--gpu','0','--batch-dir',str(active/'offline_eval_20261202/native_batch'),'--assets-manifest',str(dep/'assets-manifest.json')]
 commands={'renderer':renderer,'policy':command('policy'),'simulation':command('sim')};(run/'commands.json').write_text(json.dumps(commands,indent=2))
 env=dict(os.environ,OMNI_KIT_ACCEPT_EULA='YES',MUJOCO_GL='disable',PYTHONUNBUFFERED='1',XDG_CACHE_HOME=str(root/'cache'))
 for key in ['PYTHONPATH','LD_PRELOAD','LD_LIBRARY_PATH','PYOPENGL_PLATFORM']:env.pop(key,None)
 processes=[];result=None
 def interrupt(signum,frame):raise KeyboardInterrupt('Run interrupted')
 signal.signal(signal.SIGTERM,interrupt)
 try:
  with (run/'renderer.log').open('w') as rl,(run/'policy.log').open('w') as pl,(run/'simulation.log').open('w') as sl:
   renderer_proc=subprocess.Popen(renderer,env=env,stdout=rl,stderr=subprocess.STDOUT);processes.append(renderer_proc)
   policy_proc=subprocess.Popen(commands['policy'],stdout=pl,stderr=subprocess.STDOUT);processes.append(policy_proc)
   deadline=time.monotonic()+600
   while not ((exchange/'figure.sock').exists() and (exchange/'policy-ready.json').exists()):
    if any(proc.poll() is not None for proc in processes):raise RuntimeError('Worker startup failed; inspect '+str(run))
    if time.monotonic()>deadline:raise TimeoutError('Worker startup')
    time.sleep(1)
   sim=subprocess.Popen(commands['simulation'],stdout=sl,stderr=subprocess.STDOUT);processes.append(sim)
   if sim.wait(timeout=3600):raise RuntimeError('Simulation failed; inspect '+str(run))
   policy_proc.wait(timeout=30);result=json.loads((run/'simulation/outcome.json').read_text())
 finally:
  for name in names.values():subprocess.run(['docker','stop','--time','10',name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=30)
  for proc in processes:
   if proc.poll() is None:
    proc.terminate()
    try:proc.wait(timeout=30)
    except subprocess.TimeoutExpired:proc.kill();proc.wait()
  receipt={'workers_stopped':all(proc.poll() is not None for proc in processes),'run':str(run),'result':result,'preflight':pre,'release':identity['id'],'scene_sha256':identity['scene']['sha256'],'checkpoint_mode':'custom' if args.allow_custom_checkpoint else 'reference','checkpoint_files_verified':verified_checkpoint_files,'runtime_image_ids':image_ids}
  (run/'result.json').write_text(json.dumps(receipt,indent=2));(root/'latest-run.json').write_text(json.dumps({'run':str(run),'status':result.get('status') if result else 'ERROR','workers_stopped':receipt['workers_stopped']},indent=2))
 if result:print(json.dumps({'run':str(run),'status':result['status'],'scored_seconds':result['simulated_s'],'workers_stopped':True}))
if __name__=='__main__':main()
