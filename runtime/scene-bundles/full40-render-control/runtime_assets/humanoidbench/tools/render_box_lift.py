"""Render recorded MuJoCo states; never synthesizes the box trajectory."""
import argparse,sys,os,json,asyncio
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
p=argparse.ArgumentParser();p.add_argument('--backend',choices=['mujoco','isaac'],default='mujoco');p.add_argument('--stride',type=int,default=2);p.add_argument('--run-dir',type=Path,default=R/'artifacts/g1_box_lift');p.add_argument('--frame-time',type=float);args=p.parse_args()
import numpy as np
out=args.run_dir;traj=np.load(out/'trajectory.npz');report=json.loads((out/'result.json').read_text())
if args.backend=='isaac':
 os.environ['OMNI_KIT_ACCEPT_EULA']='YES'
 from isaacsim import SimulationApp
 app=SimulationApp({'headless':True,'renderer':'RayTracedLighting','width':960,'height':720,'extra_args':['--/app/useFabricSceneDelegate=false']})
 import omni.usd,carb
 from pxr import UsdGeom,Gf
 from omni.kit.viewport.utility import get_active_viewport,capture_viewport_to_file
 import omni.kit.renderer_capture
 from humanoidbench.dual_engine import DualEngine
 def wait(coro):
  task=asyncio.ensure_future(coro)
  while not task.done():app.update()
  return task.result()
 wait(omni.usd.get_context().open_stage_async(str(R/'isaac_assets/factory/dual_render.usdc')))
 stage=omni.usd.get_context().get_stage();engine=DualEngine('factory',stage,robot=True,task='I10');e=engine.env
 view=get_active_viewport();view.camera_path='/World/Camera';view.resolution=(960,720)
 target=Gf.Vec3d(2,1.65,.9);eye=Gf.Vec3d(4.3,-.9,2.4);UsdGeom.Xformable(stage.GetPrimAtPath('/World/Camera')).GetOrderedXformOps()[0].Set(Gf.Matrix4d().SetLookAt(eye,target,Gf.Vec3d(0,0,1)).GetInverse())
 for prim in stage.Traverse():
  if prim.GetTypeName()=='Xform' and any(x in prim.GetName().lower() for x in ['ceiling','roof_beam']):UsdGeom.Imageable(prim).MakeInvisible()
else:
 os.environ['MUJOCO_GL']='egl'
 import mujoco
 from humanoidbench.env import SceneEnv
 e=SceneEnv('factory',robot=True,task='I10');cam=mujoco.MjvCamera();mujoco.mjv_defaultCamera(cam);cam.lookat[:]=[2,1.65,.9];delta=np.array([2.3,-2.55,1.5]);cam.distance=np.linalg.norm(delta);cam.azimuth=np.degrees(np.arctan2(-delta[1],-delta[0]));cam.elevation=-np.degrees(np.arctan2(delta[2],np.linalg.norm(delta[:2])));e.camera=lambda *a:cam
from PIL import Image,ImageDraw,ImageFont
frames=out/(args.backend+'_frames');frames.mkdir(exist_ok=True)
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
indices=[int(np.argmin(abs(traj['time']-args.frame_time)))] if args.frame_time is not None else list(range(0,len(traj['time']),args.stride))
for n,i in enumerate(indices):
 e.data.qpos[:]=traj['qpos'][i];e.data.qvel[:]=traj['qvel'][i];e.data.time=float(traj['time'][i])
 if args.backend=='isaac':
  engine.sync()
  for _ in range(3 if n else 40):app.update()
  path=frames/f'{n:04d}.png';cap=capture_viewport_to_file(view,str(path));wait(cap.wait_for_result(completion_frames=2));omni.kit.renderer_capture.acquire_renderer_capture_interface().wait_async_capture();im=Image.open(path).convert('RGB')
 else:
  mujoco.mj_forward(e.model,e.data);im=Image.fromarray(e.render(width=960,height=720))
 draw=ImageDraw.Draw(im);draw.rectangle((0,0,960,65),fill='#142337');row=report['rows'][i];draw.text((12,8),f"G1 + Dex3 | MuJoCo physics | t={traj['time'][i]:.2f}s | lift={row['lift_m']*100:.1f} cm",font=font,fill='white');draw.text((12,34),('GROOT WBC FREE BASE | no fixture / no box pose commands' if report.get('balance_assist') is False else 'PELVIS FIXTURE | no box weld / no box pose commands'),font=font,fill='#ffd787');im.save(frames/f'{n:04d}.png')
 if args.frame_time is not None:im.save(out/'single_view.png')
 if n%20==0:print(args.backend,n,flush=True)
if args.backend=='isaac':engine.close();app.close()
else:e.close()
