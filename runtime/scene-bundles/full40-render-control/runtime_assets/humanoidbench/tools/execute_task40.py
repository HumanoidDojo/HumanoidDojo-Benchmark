"""Run contact-driven task attempts, recording actual state and execution video."""
from pathlib import Path
import sys,os,json,argparse,hashlib,datetime,subprocess,traceback
os.environ.setdefault('MUJOCO_GL','egl')
import numpy as np
import mujoco
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.env import SceneEnv,SCENES
from humanoidbench.tasks import catalog,spec
from humanoidbench.execution.plans import program
from humanoidbench.execution.controller import TaskController
p=argparse.ArgumentParser();p.add_argument('--scene',choices=SCENES,required=True);p.add_argument('--task');p.add_argument('--output',type=Path,default=R/'artifacts/task40_manipulation');p.add_argument('--no-video',action='store_true');args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
for task in catalog():
 if args.scene not in task['scenes'] or args.task and args.task!=task['id']:continue
 folder=args.output/f'{args.scene}_{task["id"]}';folder.mkdir(exist_ok=True);prog=program(args.scene,task['id']);(folder/'program.json').write_text(json.dumps(prog,ensure_ascii=False,indent=2));qs=[];vs=[];ts=[];frames=[];ink=[];metrics=[];writer=None
 result={'task_id':task['id'],'scene':args.scene,'instruction':task['instruction'],'started_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'success':False,'controller_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (R/'humanoidbench/execution').glob('*.py')},'execution_status':'RUNNING','controller':'scripted contact IK + GR00T WBC','simulation_only':True,'object_pose_writes_after_reset':0,'object_welds_added':0,'object_assistance_forces_added':0,'existing_environment_mechanisms':'magnetic whiteboard / foot pedal linkage retained','initialization':'task-specific collision-free robot approach spawn; authored object states unchanged'}
 try:
  with SceneEnv(args.scene,robot=True,task=task['id']) as e:
   cam=mujoco.MjvCamera();mujoco.mjv_defaultCamera(cam);cam.distance=3.4;cam.elevation=-25;cam.azimuth=135
   if not args.no_video:
    writer=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','800x600','-r','10','-i','-','-an','-c:v','libx264','-preset','fast','-crf','23','-pix_fmt','yuv420p','-movflags','+faststart',str(folder/'mujoco_execution.mp4')],stdin=subprocess.PIPE)
   def record(stage,values):
    qs.append(e.data.qpos.copy());vs.append(e.data.qvel.copy());ts.append(float(e.data.time));ink.append(e.whiteboard.erased.copy());metrics.append({'t':float(e.data.time),'stage':stage,'metrics':values})
    if writer:
     root=e.data.xpos[e.model.body('g1_pelvis').id];cam.lookat[:]=root+np.array([0,0,.15]);e.camera=lambda *a:cam
     im=Image.fromarray(e.render(width=800,height=600));draw=ImageDraw.Draw(im);draw.rectangle((0,0,800,55),fill='#152333');draw.text((10,5),f"{args.scene} / {task['id']} | t={e.data.time:.1f}s | {stage['kind']}: {stage['object']}",font=font,fill='white');draw.text((10,30),'ACTUAL CONTACT ATTEMPT | MuJoCo physics | no prop teleport/weld',font=font,fill='#ffdc90');writer.stdin.write(np.asarray(im).tobytes())
     if len(ts)==1:im.save(folder/'start.png')
     im.save(folder/'last.png')
   control=TaskController(e,prog,record);result['reset']=control.initialize();result['model_sha256']=hashlib.sha256(e.xml_path.read_bytes()).hexdigest();record(prog['steps'][0],{'initial':True});result['success']=control.run();result['stages']=control.stage_records;result['sim_seconds']=float(e.data.time);result['safety_failure']=control.safety_failure;result['execution_status']='PASS' if result['success'] else 'FAIL';result['full_sequence_completed']=result['success']
 except Exception as exc:
  result.update(execution_status='ERROR',error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc());print(result['traceback'],flush=True)
 finally:
  if writer:writer.stdin.close();writer.wait();result['video_returncode']=writer.returncode
  np.savez_compressed(folder/'trajectory.npz',qpos=qs,qvel=vs,time=ts,ink=ink)
  (folder/'metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2));result['finished_at']=datetime.datetime.now(datetime.timezone.utc).isoformat();result['recorded_frames']=len(ts);(folder/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(args.scene,task['id'],result['execution_status'],result.get('sim_seconds'),next((x.get('reason') for x in result.get('stages',[]) if x['status'] in ['FAIL','ERROR']),result.get('error')),flush=True)
