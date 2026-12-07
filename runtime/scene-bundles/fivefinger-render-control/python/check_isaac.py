"""HumanoidDojo frozen training-view rendering; no physics or task-policy steps."""
import asyncio,gc,hashlib,importlib.metadata,json,os,platform,runpy,sys,time
from pathlib import Path
sys.path[:0]=['/opt/isaac','/bundle/python','/scenes/python']
os.environ['OMNI_KIT_ACCEPT_EULA']='YES'
os.environ['MPLBACKEND']='Agg'
B=Path('/bundle');O=Path('/output');started=time.monotonic()
sys.argv.extend(['--portable-root','/tmp/isaac'])
from isaacsim import SimulationApp
app=SimulationApp(dict(headless=True,renderer='RaytracedLighting',width=640,height=480,active_gpu=0,physics_gpu=0,multi_gpu=False,disable_viewport_updates=True,
 extra_args=['--/app/useFabricSceneDelegate=false','--/UJITSO/enabled=false','--/log/file=/output/kit.log','--/app/extensions/registryEnabled=false']))
import numpy as np,mujoco,carb,omni.usd,omni.timeline,omni.replicator.core as rep
import pxr
from pxr import Gf,Sdf,UsdGeom
from PIL import Image
from g1_humanoidbench_cameras import world_camera,capture_isaac_rgb,CameraFrameUnavailable
from training_visual_fixes import apply_sugar_opacity_fix
from load_visual import load
import fivefinger
versions={name:importlib.metadata.version(name) for name in ['isaacsim','isaacsim-kernel','numpy','mujoco','Pillow','scipy','PyYAML']}
module_paths={name:str(module.__file__) for name,module in [('numpy',np),('mujoco',mujoco),('pxr.UsdGeom',UsdGeom)]}
if any(not p.startswith('/opt/isaac/') for p in module_paths.values()):raise ValueError('Isaac module origin mismatch '+json.dumps(module_paths))
ALIASES={'S01':'ODEN','S02':'S02','S03':'S03','S04':'COFFEE'}
def wait(coro):
 task=asyncio.ensure_future(coro)
 while not task.done():app.update()
 return task.result()
def pose(model,data,index,geom=False):
 matrix=np.eye(4);matrix[:3,:3]=(data.geom_xmat[index] if geom else data.xmat[index]).reshape(3,3).T;matrix[3,:3]=data.geom_xpos[index] if geom else data.xpos[index]
 if geom and model.geom_type[index]==mujoco.mjtGeom.mjGEOM_BOX:matrix[:3,:3]=np.diag(model.geom_size[index])@matrix[:3,:3]
 return Gf.Matrix4d(matrix.tolist())
product=None
try:
 wait(omni.usd.get_context().open_stage_async(str(B/'Right80_Portable/Open_MovingCamera.usdc')))
 stage=omni.usd.get_context().get_stage();stage.SetEditTarget(stage.GetSessionLayer());fix,guards=apply_sugar_opacity_fix(stage)
 timeline=omni.timeline.get_timeline_interface();timeline.stop();settings=carb.settings.get_settings()
 for key in ('/app/asyncRendering','/omni/replicator/asyncRendering','/exts/isaacsim.core.throttling/enable_async','/app/viewport/grid/enabled','/omni/replicator/captureOnPlay','/rtx/post/motionblur/enabled'):settings.set(key,False)
 settings.set('/rtx/post/aa/op',0)
 visual,vd=load('/scenes')
 paths={name:'/World/'+name for name in ('foil_tray','grill','sausage_skewer_0','sausage_skewer_1','sausage_skewer_2','white_mug','cleaning_dustpan','cleaning_brush','sweep_ball','oden_paper_cup')}
 paths.update(sugar_bowl='/World/sugar_bowl_set/sugar_bowl',sugar_cube_01='/World/sugar_bowl_set/sugar_cube_01',oden_cooker='/World/oden_counter_set',oden_cooker_lid='/World/oden_counter_set/oden_lid')
 for i in range(visual.nbody):
  name=visual.body(i).name
  if name.startswith(('oden_fish_','oden_meat_','oden_surimi_')):paths[name]='/World/oden_counter_set/'+name.removeprefix('oden_')
 cache=UsdGeom.XformCache(0);bindings=[]
 for name,path in paths.items():
  prim=stage.GetPrimAtPath(path)
  if not prim:raise ValueError('Missing original USD prim '+path)
  offset=cache.GetLocalToWorldTransform(prim)*pose(visual,vd,visual.body(name).id).GetInverse()
  xf=UsdGeom.Xformable(prim);xf.ClearXformOpOrder();xf.SetResetXformStack(True);bindings.append((name,False,xf.AddTransformOp(opSuffix='humanoiddojo'),offset))
 hidden=[]
 for prim in stage.GetPrimAtPath('/World/G1').GetChildren():
  index=int(prim.GetName().split('_')[-1]);name=visual.geom(index).name
  if name.startswith(('hb_d405_left_','hb_d405_right_')):UsdGeom.Imageable(prim).MakeInvisible();hidden.append(str(prim.GetPath()))
  xf=UsdGeom.Xformable(prim);xf.ClearXformOpOrder();xf.SetResetXformStack(True);bindings.append((index,True,xf.AddTransformOp(opSuffix='humanoiddojo'),Gf.Matrix4d(1.)))
 if len(hidden)!=24:raise ValueError('Training view must hide exactly 24 wrist-camera geometries')
 profile=runpy.run_path(str(B/'Right80_Portable/Store_Right80/apply_recording_profile.py'))
 sample=json.loads((B/'training_camera_reference/ODEN/30hz/source_manifest.json').read_text())['camera_metadata']['ego_view'];camera_path=sample['usd_camera']
 for prim in list(stage.Traverse()):
  if prim.IsA(UsdGeom.Camera) and str(prim.GetPath())!=camera_path:prim.SetActive(False)
 camera=UsdGeom.Camera.Define(stage,camera_path);camera.CreateClippingRangeAttr(Gf.Vec2f(.01,1000));camera.ClearXformOpOrder();camera_op=camera.AddTransformOp()
 product=rep.create.render_product(camera_path,(640,480));annotator=rep.AnnotatorRegistry.get_annotator('rgb');annotator.attach([product]);results=[];frames=0
 for task,native in ALIASES.items():
  folder=O/task;folder.mkdir();model=fivefinger.load_model(task);data=mujoco.MjData(model);fivefinger.restore(model,data,task,0)
  statefile=Path('/states')/task/'states.npz';binding=json.loads((statefile.parent/'result.json').read_text())
  if binding['task_id']!=task or binding['trial']!=0 or binding['states_sha256']!=hashlib.sha256(statefile.read_bytes()).hexdigest() or binding['scene_manifest_sha256']!=hashlib.sha256(Path('/scenes/manifests/files.json').read_bytes()).hexdigest():raise ValueError('State/scene identity mismatch')
  states=np.load(statefile,allow_pickle=False)
  registered=[]
  for name,geom,transform,offset in bindings:
   index=int(name) if geom else model.body(name).id
   if geom:
    if model.geom(index).name!=visual.geom(index).name or model.body(int(model.geom_bodyid[index])).name!=visual.body(int(visual.geom_bodyid[index])).name:raise ValueError('Visual geometry identity mismatch')
    for key in ('geom_type','geom_size','geom_pos','geom_quat'):
     if not np.array_equal(getattr(model,key)[index],getattr(visual,key)[index]):raise ValueError('Visual geometry attribute mismatch '+key)
   registered.append((index,geom,transform,offset))
  for rate in (30,50):
   p=B/'training_camera_reference'/native/f'{rate}hz';meta=json.loads((p/'source_manifest.json').read_text())['camera_metadata']['ego_view']
   for attr,key in [(camera.CreateFocalLengthAttr,'focal_length_mm'),(camera.CreateHorizontalApertureAttr,'horizontal_aperture_mm'),(camera.CreateVerticalApertureAttr,'vertical_aperture_mm')]:attr(meta[key])
   profile['apply_recording_profile']([camera_path],p/'render_profile.json')
   for i,label in enumerate(states['labels']):
    data.qpos[:]=states['qpos'][i];data.qvel[:]=states['qvel'][i];data.time=float(states['time'][i]);mujoco.mj_kinematics(model,data);mujoco.mj_comPos(model,data);mujoco.mj_camlight(model,data)
    with Sdf.ChangeBlock():
     for index,geom,transform,offset in registered:transform.Set(offset*pose(model,data,index,geom))
     eye,forward,up=world_camera(model,data,(meta['parent_body'],meta['position_in_parent_m'],meta['forward_in_parent']))
     camera_op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*(eye+forward)),Gf.Vec3d(*up)).GetInverse())
    for attempt in range(120 if frames==0 else 8):
     try:rgb=capture_isaac_rgb(rep.orchestrator,timeline,{'ego_view':annotator})['ego_view'];break
     except CameraFrameUnavailable:app.update()
    else:raise ValueError('No valid training-view frame')
    # Allow materials and temporal filters to settle at the same frozen state.
    warmup_frames=32 if frames==0 else 8
    for _ in range(warmup_frames):
     previous=rgb
     rgb=capture_isaac_rgb(rep.orchestrator,timeline,{'ego_view':annotator})['ego_view']
    settle_delta=float(np.mean(np.abs(rgb.astype(np.float32)-previous.astype(np.float32))))
    if settle_delta>5:raise ValueError('Render did not settle at frozen state: '+str(settle_delta))
    if rgb.shape!=(480,640,3) or rgb.dtype!=np.uint8 or rgb.std()<5:raise ValueError('Blank or invalid RTX image')
    profile['assert_recording_profile']([camera_path],p/'render_profile.json')
    name=f'{rate}hz-{label}.png';Image.fromarray(rgb).save(folder/name);frames+=1
    results.append(dict(task_id=task,profile_hz=rate,state_label=str(label),warmup_frames=warmup_frames,settle_mean_abs_delta=settle_delta,sim_time=float(data.time),file=task+'/'+name,image_sha256=hashlib.sha256((folder/name).read_bytes()).hexdigest(),std=float(rgb.std()),mean=float(rgb.mean()),profile_sha256=hashlib.sha256((p/'render_profile.json').read_bytes()).hexdigest()))
    print(task,rate,label,'rendered',flush=True)
  states.close();del model,data;gc.collect()
 for task in ALIASES:
  for rate in (30,50):
   hashes={x['image_sha256'] for x in results if x['task_id']==task and x['profile_hz']==rate}
   if len(hashes)<2:raise ValueError('Renderer did not visibly update with physical state')
 result=dict(status='passed',project='HumanoidDojo',versions=versions,python=platform.python_version(),module_paths=module_paths,renderer='Isaac Sim 5.1.0 RTX original training USD',frames=results,frame_count=frames,task_count=4,profiles=8,hidden_wrist_camera_geometries=24,sugar_opacity_fix=fix,physics_steps=0,formal_trajectory_collection=False,wall_seconds=time.monotonic()-started)
 (O/'isaac-results.json').write_text(json.dumps(result,indent=2))
finally:
 if product:product.destroy()
 app.close()
