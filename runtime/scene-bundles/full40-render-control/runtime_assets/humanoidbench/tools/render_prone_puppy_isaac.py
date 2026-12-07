"""Actual Isaac RTX close-up of the current Blender-authored puppy."""
import os,sys,asyncio,json
from pathlib import Path
os.environ['OMNI_KIT_ACCEPT_EULA']='YES';R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R));O=R/'artifacts/prone_puppy'
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'renderer':'RayTracedLighting','width':1000,'height':800,'extra_args':['--/app/useFabricSceneDelegate=false']})
import numpy as np,omni.usd,omni.kit.renderer_capture
from pxr import UsdGeom,Gf
from omni.kit.viewport.utility import get_active_viewport,capture_viewport_to_file
from humanoidbench.dual_engine import DualEngine
from humanoidbench.execution.geometry import Geometry

def wait(coro):
 t=asyncio.ensure_future(coro)
 while not t.done():app.update()
 return t.result()
wait(omni.usd.get_context().open_stage_async(str(R/'isaac_assets/reference_apartment/dual_render.usdc')))
s=omni.usd.get_context().get_stage();e=DualEngine('reference_apartment',s,task='H06')
for p in s.Traverse():
 if p.GetTypeName()=='Xform' and any(k in p.GetName().lower() for k in ['ceiling','roof_beam']):UsdGeom.Imageable(p).MakeInvisible()
lo,hi=Geometry(e.env).bounds('H_doll_floor');target=(lo+hi)/2
view=get_active_viewport();view.camera_path='/World/Camera';view.resolution=(1000,800)
cam=UsdGeom.Camera(s.GetPrimAtPath('/World/Camera'));cam.GetVerticalApertureAttr().Set(20.955);cam.GetHorizontalApertureAttr().Set(20.955*1.25);cam.GetFocalLengthAttr().Set(28)
for label,delta in [('three_quarter',[-.55,.48,.31]),('side',[0,.70,.31])]:
 eye=target+delta
 UsdGeom.Xformable(cam.GetPrim()).GetOrderedXformOps()[0].Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(0,0,1)).GetInverse())
 e.sync()
 for _ in range(35):app.update()
 cap=capture_viewport_to_file(view,str(O/f'isaac_{label}.png'));wait(cap.wait_for_result(completion_frames=4));omni.kit.renderer_capture.acquire_renderer_capture_interface().wait_async_capture()
(O/'isaac_sync.json').write_text(json.dumps(e.pose_error(),indent=2));e.close();app.close()
