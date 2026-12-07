import os,sys,json,asyncio
from pathlib import Path
os.environ['OMNI_KIT_ACCEPT_EULA']='YES';R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R));O=R/'artifacts/fruit_scan_revision_20261029'
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'renderer':'RayTracedLighting','width':1200,'height':900,'extra_args':['--/app/useFabricSceneDelegate=false']})
import numpy as np,omni.usd,omni.kit.renderer_capture
from pxr import UsdGeom,UsdLux,Gf
from omni.kit.viewport.utility import get_active_viewport,capture_viewport_to_file
from humanoidbench.dual_engine import DualEngine
def wait(coro):
 t=asyncio.ensure_future(coro)
 while not t.done():app.update()
 return t.result()
for row in json.loads((O/'cameras.json').read_text()):
 sc=row['scene'];wait(omni.usd.get_context().open_stage_async(str(R/'isaac_assets'/sc/'dual_render.usdc')));stage=omni.usd.get_context().get_stage();engine=DualEngine(sc,stage,robot=False,task='H08');engine.env.data.qpos[:]=np.load(O/(sc+'.npz'))['qpos'];engine.sync()
 view=get_active_viewport();view.camera_path='/World/Camera';view.resolution=(1200,900);cam=UsdGeom.Camera(stage.GetPrimAtPath('/World/Camera'));cam.GetFocalLengthAttr().Set(18.);cam.GetClippingRangeAttr().Set(Gf.Vec2f(.01,200))
 row['eye']=(np.array(row['target'])+[-.68,0,.25]).tolist()
 light=UsdLux.SphereLight.Define(stage,'/World/FruitInspectionLight');light.CreateIntensityAttr(450);light.CreateRadiusAttr(.12);light.AddTranslateOp().Set(Gf.Vec3d(*row['eye']))
 for prim in stage.Traverse():
  if prim.GetTypeName()=='Xform' and any(k in prim.GetName().lower() for k in ['ceiling','roof_beam']):UsdGeom.Imageable(prim).MakeInvisible()
 UsdGeom.Xformable(cam.GetPrim()).GetOrderedXformOps()[0].Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*row['eye']),Gf.Vec3d(*row['target']),Gf.Vec3d(0,0,1)).GetInverse())
 for _ in range(40):app.update()
 cap=capture_viewport_to_file(view,str(O/(sc+'_isaac.png')));wait(cap.wait_for_result(completion_frames=4));omni.kit.renderer_capture.acquire_renderer_capture_interface().wait_async_capture();print(sc,engine.pose_error(),flush=True)
 target=np.array(row['target']);target[0]-=.06;target[1]-=.03;eye=target+[-.32,0,.16]
 UsdGeom.Xformable(cam.GetPrim()).GetOrderedXformOps()[0].Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(0,0,1)).GetInverse())
 for _ in range(24):app.update()
 cap=capture_viewport_to_file(view,str(O/(sc+'_detail.png')));wait(cap.wait_for_result(completion_frames=4));omni.kit.renderer_capture.acquire_renderer_capture_interface().wait_async_capture();engine.close()
app.close()
