"""Render actual recorded MuJoCo skin deformation in the current Isaac scene."""
import os,sys,json,asyncio
from pathlib import Path
os.environ['OMNI_KIT_ACCEPT_EULA']='YES';R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R));O=R/'artifacts/deformable_plush'
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'renderer':'RayTracedLighting','width':960,'height':720,'extra_args':['--/app/useFabricSceneDelegate=false']})
import numpy as np,mujoco,omni.usd,omni.kit.renderer_capture
from pxr import UsdGeom,Gf
from omni.kit.viewport.utility import get_active_viewport,capture_viewport_to_file
from humanoidbench.dual_engine import DualEngine

def wait(coro):
 t=asyncio.ensure_future(coro)
 while not t.done():app.update()
 return t.result()
wait(omni.usd.get_context().open_stage_async(str(R/'isaac_assets/reference_apartment/dual_render.usdc')));stage=omni.usd.get_context().get_stage();engine=DualEngine('reference_apartment',stage,task='H06');e=engine.env;m,d=e.model,e.data
for prim in stage.Traverse():
 if prim.GetTypeName()=='Xform' and any(k in prim.GetName().lower() for k in ['ceiling','roof_beam']):UsdGeom.Imageable(prim).MakeInvisible()
view=get_active_viewport();view.camera_path='/World/Camera';view.resolution=(960,720);camera=UsdGeom.Camera(stage.GetPrimAtPath('/World/Camera'));camera.GetFocalLengthAttr().Set(23.)
b=m.body('H_doll_floor').id;qa=m.jnt_qposadr[m.body_jntadr[b]];base=d.qpos[qa:qa+7].copy();rot=d.xmat[b].reshape(3,3).copy();target=base[:3]+[0,0,.15];eye=target+[.48,.85,.40]
UsdGeom.Xformable(camera.GetPrim()).GetOrderedXformOps()[0].Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(0,0,1)).GetInverse())
proto=mujoco.MjModel.from_xml_path(str(O/'compression.xml'));snap=json.loads((O/'snapshots.json').read_text());report=[]
for label,state in snap.items():
 q=np.array(state['qpos']);d.qpos[qa:qa+3]=base[:3]+rot@(q[:3]-[0,0,.002]);out=np.empty(4);mujoco.mju_mulQuat(out,base[3:],q[3:7]);d.qpos[qa+3:qa+7]=out
 for pb in range(proto.nbody):
  name=proto.body(pb).name
  if name.startswith('H_doll_floor_volume_'):
   src=proto.jnt_qposadr[proto.body_jntadr[pb]];dst=m.jnt_qposadr[m.body_jntadr[m.body(name).id]];d.qpos[dst:dst+3]=q[src:src+3]
 engine.sync();error=engine.pose_error();assert error['deformed_vertices_m']<2e-6;report.append({'state':label,**error})
 for _ in range(24):app.update()
 cap=capture_viewport_to_file(view,str(O/f'isaac_{label}.png'));wait(cap.wait_for_result(completion_frames=4));omni.kit.renderer_capture.acquire_renderer_capture_interface().wait_async_capture()
(O/'dual_sync_validation.json').write_text(json.dumps(report,indent=2));engine.close();app.close()
