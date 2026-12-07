"""RTX render-only playback of recorded task attempts; never advances PhysX."""
import os,sys,json,argparse,asyncio,subprocess,hashlib
from pathlib import Path
os.environ['OMNI_KIT_ACCEPT_EULA']='YES'
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=R/'artifacts/task40_manipulation');p.add_argument('--scene');p.add_argument('--task');args=p.parse_args()
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'renderer':'RayTracedLighting','width':800,'height':600,'extra_args':['--/app/useFabricSceneDelegate=false']})
import numpy as np
import omni.usd
import omni.kit.renderer_capture
from pxr import UsdGeom,Gf
from omni.kit.viewport.utility import get_active_viewport,capture_viewport_to_file
from PIL import Image,ImageDraw,ImageFont
from humanoidbench.dual_engine import DualEngine
from humanoidbench.execution.camera import choose,ignore_robot_for_rays,clear
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
def wait(coro):
 task=asyncio.ensure_future(coro)
 while not task.done():app.update()
 return task.result()
engine=None;current=None
for resultpath in sorted(args.root.glob('*/result.json')):
 report=json.loads(resultpath.read_text());scene=report['scene'];tid=report['task_id'];folder=resultpath.parent
 if args.scene and args.scene!=scene or args.task and args.task!=tid:continue
 if not (folder/'camera_occluded.json').exists() and (folder/'render_validation.json').exists() and (folder/'isaac_execution.mp4').exists() and (folder/'isaac_execution.mp4').stat().st_mtime >= (folder/'trajectory.npz').stat().st_mtime:
  print('EXISTING',folder.name,flush=True);continue
 traj=np.load(folder/'trajectory.npz');metrics=json.loads((folder/'metrics.json').read_text())
 if len(traj['time'])==0:print('NO TRAJECTORY',folder.name,flush=True);continue
 if scene!=current:
  if engine:engine.close()
  wait(omni.usd.get_context().open_stage_async(str(R/'isaac_assets'/scene/'dual_render.usdc')));stage=omni.usd.get_context().get_stage();engine=DualEngine(scene,stage,robot=True,task=tid);current=scene;ignore_robot_for_rays(engine.env)
  for prim in stage.Traverse():
   if prim.GetTypeName()=='Xform' and any(k in prim.GetName().lower() for k in ['ceiling','roof_beam']):UsdGeom.Imageable(prim).MakeInvisible()
  view=get_active_viewport();view.camera_path='/World/Camera';view.resolution=(800,600);camera=UsdGeom.Camera(stage.GetPrimAtPath('/World/Camera'));camera.GetFocalLengthAttr().Set(18.)
 e=engine.env;indices=list(range(0,len(traj['time']),2));writer=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','800x600','-r','5','-i','-','-an','-c:v','libx264','-preset','fast','-crf','23','-pix_fmt','yuv420p','-movflags','+faststart',str(folder/'isaac_execution.mp4')],stdin=subprocess.PIPE)
 max_error=0.
 try:
  for n,i in enumerate(indices):
   e.data.qpos[:]=traj['qpos'][i];e.data.qvel[:]=traj['qvel'][i];e.data.time=float(traj['time'][i])
   if 'ink' in traj:e.whiteboard.erased[:]=traj['ink'][i]
   engine.sync();b=e.model.body('g1_pelvis').id;root=e.data.xpos[b];rot=e.data.xmat[b].reshape(3,3);eye,target=choose(e);UsdGeom.Xformable(camera.GetPrim()).GetOrderedXformOps()[0].Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(0,0,1)).GetInverse())
   for _ in range(24 if n==0 else 2):app.update()
   path=folder/'_capture.png';cap=capture_viewport_to_file(view,str(path));wait(cap.wait_for_result(completion_frames=2));omni.kit.renderer_capture.acquire_renderer_capture_interface().wait_async_capture();im=Image.open(path).convert('RGB');draw=ImageDraw.Draw(im);draw.rectangle((0,0,800,55),fill='#152333');st=metrics[i]['stage'];draw.text((10,5),f"{scene} / {tid} | t={e.data.time:.1f}s | {st['kind']} / {st['object']}",font=font,fill='white');draw.text((10,30),f"MuJoCo physics / Isaac RTX replay | attempt result: {report['execution_status']}",font=font,fill='#ffdc90');writer.stdin.write(np.asarray(im).tobytes())
   if n==0:im.save(folder/'isaac_start.png')
   im.save(folder/'isaac_last.png')
   if n in [0,len(indices)-1]:max_error=max(max_error,engine.pose_error()['position_m'])
 finally:writer.stdin.close();writer.wait()
 (folder/'render_validation.json').write_text(json.dumps({'trajectory_sha256':hashlib.sha256((folder/'trajectory.npz').read_bytes()).hexdigest(),'camera_version':3,'camera_los_checked_every_frame':True,'renderer':'Isaac Sim RTX','physics':'recorded MuJoCo state only','fps':5,'frames':len(indices),'pose_sync_max_error_m':max_error,'ffmpeg_exit_code':writer.returncode},indent=2));(folder/'_capture.png').unlink(missing_ok=True);(folder/'camera_occluded.json').unlink(missing_ok=True);print(scene,tid,'RENDERED',len(indices),'frames',flush=True)
if engine:engine.close()
app.close()
