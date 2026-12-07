"""Render the validated task initial states in Isaac, with MuJoCo state authority."""
import os,sys,json,asyncio
from pathlib import Path
os.environ['OMNI_KIT_ACCEPT_EULA']='YES';R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R));OUT=R/'artifacts/task40_layout_revision'
import argparse
parser=argparse.ArgumentParser();parser.add_argument('--scene');args=parser.parse_args()
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'renderer':'RayTracedLighting','width':960,'height':720,'extra_args':['--/app/useFabricSceneDelegate=false']})
import numpy as np,omni.usd,omni.kit.renderer_capture
from pxr import UsdGeom,Gf
from omni.kit.viewport.utility import get_active_viewport,capture_viewport_to_file
from humanoidbench.dual_engine import DualEngine
from humanoidbench.tasks import spec
from humanoidbench.execution.camera import choose,ignore_robot_for_rays

def wait(coro):
 t=asyncio.ensure_future(coro)
 while not t.done():app.update()
 return t.result()
engine=None;current=None;report=[r for r in json.loads((OUT/'isaac_validation.json').read_text()) if r['scene']!=args.scene] if args.scene and (OUT/'isaac_validation.json').exists() else []
for folder in sorted(OUT.glob('*_*[0-9][0-9]')):
 result=json.loads((folder/'result.json').read_text());scene=result['scene'];tid=result['task']
 if args.scene and scene!=args.scene:continue
 if scene!=current:
  if engine:engine.close()
  wait(omni.usd.get_context().open_stage_async(str(R/'isaac_assets'/scene/'dual_render.usdc')));stage=omni.usd.get_context().get_stage();engine=DualEngine(scene,stage,robot=True,task=tid);current=scene;ignore_robot_for_rays(engine.env)
  for prim in stage.Traverse():
   if prim.GetTypeName()=='Xform' and any(k in prim.GetName().lower() for k in ['ceiling','roof_beam']):UsdGeom.Imageable(prim).MakeInvisible()
  view=get_active_viewport();view.camera_path='/World/Camera';view.resolution=(960,720);camera=UsdGeom.Camera(stage.GetPrimAtPath('/World/Camera'));camera.GetFocalLengthAttr().Set(18.)
 e=engine.env;e.task=spec(scene,tid);e.reset();e.data.qpos[:]=np.load(folder/'initial.npz')['qpos'];e.data.qvel[:]=0;engine.sync()
 if 'camera' in result:eye,target=result['camera']['eye'],result['camera']['target']
 else:eye,target=choose(e)
 camera.GetVerticalApertureAttr().Set(20.955);camera.GetHorizontalApertureAttr().Set(20.955*4/3);camera.GetFocalLengthAttr().Set(20.955/(2*np.tan(np.deg2rad(result.get('camera',{}).get('vertical_fov',50)/2))))
 UsdGeom.Xformable(camera.GetPrim()).GetOrderedXformOps()[0].Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(0,0,1)).GetInverse())
 for _ in range(28):app.update()
 cap=capture_viewport_to_file(view,str(folder/'isaac.png'));wait(cap.wait_for_result(completion_frames=4));omni.kit.renderer_capture.acquire_renderer_capture_interface().wait_async_capture()
 err=engine.pose_error();report.append({'scene':scene,'task':tid,'pose_error':err,'source_sha256':result['source_sha256']});print(scene,tid,err,flush=True)
(OUT/'isaac_validation.json').write_text(json.dumps(report,indent=2));engine.close();app.close()
