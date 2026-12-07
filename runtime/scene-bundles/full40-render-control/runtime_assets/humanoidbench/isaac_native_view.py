"""Original Blender USD with native PhysX; no MuJoCo runtime or pose bridge."""
import argparse,asyncio,json,os,sys,traceback
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__);p.add_argument('scene',choices=['office','retail','factory','reference_apartment']);p.add_argument('--diagnostic-no-collisions',action='store_true',help=argparse.SUPPRESS);p.add_argument('--render',action='store_true');p.add_argument('--verify',action='store_true');p.add_argument('--smoke-frames',type=int,default=0);p.add_argument('--path-tracing',action='store_true',help='Use path tracing (now the default)');p.add_argument('--realtime',action='store_true',help='Faster RTX preview; indirect light differs from path tracing');args=p.parse_args()
os.environ['OMNI_KIT_ACCEPT_EULA']='YES'
from isaacsim import SimulationApp
app=SimulationApp({'extra_args':['--/app/useFabricSceneDelegate=false'],'headless':args.render or args.verify,'renderer':'RayTracedLighting' if (args.realtime or args.verify) and not args.render else 'PathTracing','width':1440,'height':1080})
import carb,carb.input,omni.usd,omni.ui as ui,omni.appwindow
from pxr import UsdGeom,UsdPhysics,PhysxSchema,Gf
from isaacsim.core.api import SimulationContext
from isaacsim.core.prims import RigidPrim
from omni.kit.viewport.utility import get_active_viewport,capture_viewport_to_file
import omni.kit.renderer_capture
settings=carb.settings.get_settings();settings.set('/app/viewport/grid/enabled',False);settings.set('/rtx/pathtracing/spp',4);settings.set('/rtx/pathtracing/totalSpp',256);settings.set('/physics/updateToUsd',True)

def wait(coro):
 task=asyncio.ensure_future(coro)
 while not task.done():app.update()
 return task.result()

try:
 data=json.loads((R/'isaac_assets'/args.scene/'native_interactions.json').read_text());items=data['items']
 wait(omni.usd.get_context().open_stage_async(str(R/'isaac_assets'/args.scene/'native.usdc')))
 looks=json.loads((R/'isaac_assets/source_looks.json').read_text())[args.scene]
 calibration=looks.get('render_calibration',{}).get('isaac',{})
 if calibration.get('ocio_config'):
  settings.set('/rtx/post/tonemap/ocio/cfgFilePath',str((R/calibration['ocio_config']).with_name('isaac_agx.ocio')))
  settings.set('/rtx/post/tonemap/ocio/currentDisplay','sRGB')
  settings.set('/rtx/post/tonemap/ocio/currentView',looks['view']['transform'])
  settings.set('/rtx/post/tonemap/ocio/currentLook','')
  settings.set('/rtx/post/tonemap/ocio/enabled',True)
  settings.set('/rtx/background/source/type',2)
  settings.set('/rtx/background/source/color',[.65,.65,.65])
  print('BLENDER_OCIO',looks['view'],flush=True)
 stage=omni.usd.get_context().get_stage();view=get_active_viewport();view.camera_path='/World/Camera';view.resolution=(1440,1080)
 for prim in stage.Traverse():
  if prim.HasAPI(UsdPhysics.CollisionAPI):
   if args.diagnostic_no_collisions:UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)
   c=PhysxSchema.PhysxCollisionAPI.Apply(prim);c.CreateContactOffsetAttr(.0005);c.CreateRestOffsetAttr(0)
 ceilings=[UsdGeom.Imageable(p) for p in stage.Traverse() if p.GetTypeName()=='Xform' and any(t in p.GetName().lower() for t in ('ceiling','roof_beam'))]
 for ceiling in ceilings:ceiling.MakeInvisible()
 sim=SimulationContext(physics_dt=1/120,rendering_dt=1/60,stage_units_in_meters=1,physics_prim_path='/World/PhysicsScene',backend='numpy',device='cpu')
 sim.initialize_physics();sim.play()
 bodies=RigidPrim(prim_paths_expr=data.get('rigid_paths',[it['path'] for it in items]),name='native_interactive',reset_xform_properties=True);bodies.initialize()
 paths=list(bodies.prim_paths);indices={path:i for i,path in enumerate(paths)}
 start_p,start_q=bodies.get_world_poses();start_p=start_p.copy();start_q=start_q.copy();sim.pause()
 drives={it['id']:UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(it['joint']),it['drive']) for it in items if it['kind']=='door'}
 # Passive mechanisms stay passive in saved assets. An explicit preview
 # command temporarily acts as a bounded actuator, then releases its servo.
 passive_drive_parameters={name:(float(d.GetStiffnessAttr().Get()),float(d.GetDampingAttr().Get()),float(d.GetMaxForceAttr().Get())) for name,d in drives.items() if float(d.GetStiffnessAttr().Get())==0.}
 def release_manual_drives():
  for name,(stiffness,damping,force) in passive_drive_parameters.items():
   drive=drives[name];drive.GetStiffnessAttr().Set(stiffness);drive.GetDampingAttr().Set(damping);drive.GetMaxForceAttr().Set(force)
 running=False;motion=0;selected=0;undo=[];commands=[];status='Native PhysX | paused';window=None;label=None
 statefile=R/'artifacts/states'/f"native_{args.scene}.npz"
 def snapshot():
  a,b=bodies.get_world_poses();return a.copy(),b.copy(),bodies.get_velocities().copy(),{k:float(v.GetTargetPositionAttr().Get()) for k,v in drives.items()}
 def sync_paused_visuals(a,b):
  # PhysX tensors update immediately; paused USD rendering needs the same native poses.
  for path,pos,quat in zip(paths,a,b):
   q=Gf.Quatd(float(quat[0]),Gf.Vec3d(*map(float,quat[1:])))
   for op in UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetOrderedXformOps():
    if op.GetOpType()==UsdGeom.XformOp.TypeTranslate:op.Set(Gf.Vec3d(*map(float,pos)))
    elif op.GetOpType()==UsdGeom.XformOp.TypeOrient:op.Set(Gf.Quatf(q) if op.GetPrecision()==UsdGeom.XformOp.PrecisionFloat else q)
    elif op.GetOpType()==UsdGeom.XformOp.TypeTransform:op.Set(Gf.Matrix4d().SetRotate(q).SetTranslateOnly(Gf.Vec3d(*map(float,pos))))
 def restore(snapshot):
  release_manual_drives()
  a,b,v,targets=snapshot;bodies.set_world_poses(a,b);bodies.set_velocities(v)
  for k,x in targets.items():drives[k].GetTargetPositionAttr().Set(x)
  if not args.verify:sync_paused_visuals(a,b);app.update()
 def camera(kind):
  if kind=='3' and stage.GetPrimAtPath('/World/SourceCamera'):
   for ceiling in ceilings:ceiling.MakeVisible()
   view.camera_path='/World/SourceCamera';return
  if kind in ('1','2'):
   for ceiling in ceilings:ceiling.MakeInvisible()
  x,y=data['size'][:2];target=Gf.Vec3d(x/2,y/2,.4);eye=target+Gf.Vec3d(2,-max(x,y)*.55,max(x,y)*1.9);up=Gf.Vec3d(0,0,1)
  if kind=='1':eye=target+Gf.Vec3d(0,0,max(x,y)*2.1);up=Gf.Vec3d(0,1,0)
  if kind=='F':
   a,_=bodies.get_world_poses();target=Gf.Vec3d(*map(float,a[indices[items[selected]['path']]]));eye=target+Gf.Vec3d(2,-2,2)
  UsdGeom.Xformable(stage.GetPrimAtPath('/World/Camera')).GetOrderedXformOps()[0].Set(Gf.Matrix4d().SetLookAt(eye,target,up).GetInverse());view.camera_path='/World/Camera'
 def command(key):
  global selected,running,motion,status
  it=items[selected];idx=indices[it['path']]
  if key in ['[',']']:
   selected=(selected+(1 if key==']' else -1))%len(items)
   omni.usd.get_context().get_selection().set_selected_prim_paths([items[selected]['path']],False)
  elif key=='SPACE':
   running=not running;motion=0;release_manual_drives();sim.play() if running else sim.pause()
  elif key=='R':
   sim.pause();running=False;motion=0;restore((start_p,start_q,np.zeros((len(paths),6)),{k:0 for k in drives}));undo.clear()
  elif key in ['O','P','-','='] and it['kind']=='door':
   undo.append(snapshot());drive=drives[it['id']];lo,hi=it['limits'];closed=float(np.clip(0,lo,hi));opened=hi if abs(hi-closed)>=abs(lo-closed) else lo
   value=opened if key=='O' else closed if key=='P' else np.clip(drive.GetTargetPositionAttr().Get()+(1 if key=='=' else -1)*(5 if it['drive']=='angular' else .02),lo,hi)
   if it['id'] in passive_drive_parameters:
    drive.GetStiffnessAttr().Set(60.);drive.GetDampingAttr().Set(8.);drive.GetMaxForceAttr().Set(10.)
   drive.GetTargetPositionAttr().Set(float(value));app.update();motion=120;sim.play();status='PhysX joint drive (no teleport)'
  elif key in ['J','L','K','I','N','U','Q','E'] and it['kind']=='object':
   undo.append(snapshot());running=False;motion=0;sim.pause();a,b=bodies.get_world_poses();a=a.copy();b=b.copy()
   moves={'J':(0,-.02),'L':(0,.02),'K':(1,-.02),'I':(1,.02),'N':(2,-.02),'U':(2,.02)}
   if key in moves:axis,delta=moves[key];a[idx,axis]+=delta
   else:
    q=Gf.Quatd(float(b[idx,0]),Gf.Vec3d(*map(float,b[idx,1:])));q=Gf.Rotation(Gf.Vec3d(0,0,1),5 if key=='Q' else -5).GetQuat()*q;b[idx]=[q.GetReal(),*q.GetImaginary()]
   bodies.set_world_poses(a,b);bodies.set_velocities(np.zeros((len(paths),6)))
   if not args.verify:sync_paused_visuals(a,b)
   status='Paused object pose edit'
  elif key=='B' and undo:
   running=False;motion=0;sim.pause();restore(undo.pop());status='Undone'
  elif key=='F5':
   statefile.parent.mkdir(parents=True,exist_ok=True);a,b,v,t=snapshot();np.savez(statefile,positions=a,orientations=b,velocities=v,targets=json.dumps(t),paths=json.dumps(paths));status='Saved native state'
  elif key=='F9':
   with np.load(statefile,allow_pickle=False) as saved:
    if json.loads(str(saved['paths']))!=paths:raise ValueError('State has different bodies')
    running=False;motion=0;sim.pause();restore((saved['positions'],saved['orientations'],saved['velocities'],json.loads(str(saved['targets']))));status='Restored'
  elif key in ['1','2','3','F']:camera(key)
  elif key=='V':
   for ceiling in ceilings:
    if ceiling.GetVisibilityAttr().Get()=='invisible':ceiling.MakeVisible()
    else:ceiling.MakeInvisible()
  elif key=='H' and window:window.visible=not window.visible
  undo[:]=undo[-50:]
 def frame():
  global motion
  if running or motion:
   sim.step(render=not args.verify)
   if motion:
    motion-=1
    if not motion:
     release_manual_drives()
     if not running:sim.pause()
  else:app.update()
  if label:label.text=f"{items[selected]['id']} | {items[selected]['kind']}\n{status}"

 if args.verify:
  report={'scene':args.scene,'source_sha256':data.get('source_sha256'),'diagnostic_no_collisions':args.diagnostic_no_collisions,'backend':'PhysX','mujoco_imported':'mujoco' in sys.modules,'bodies':len(items),'tests':[]}
  assert not report['mujoco_imported']
  sim.play()
  for _ in range(60):sim.step(render=False)
  a,b=bodies.get_world_poses();assert np.isfinite(a).all() and np.isfinite(b).all()
  report['displacements']={it['id']:float(np.linalg.norm(a[indices[it['path']]]-start_p[indices[it['path']]])) for it in items};report['finite_after_60_steps']=True;report['max_displacement_m']=float(np.max(np.linalg.norm(a-start_p,axis=1)))
  sim.pause();restore((start_p,start_q,np.zeros((len(paths),6)),{k:0 for k in drives}))
  for i,it in enumerate(items):
   selected=i;idx=indices[it['path']]
   if it['kind']=='door':
    p0=bodies.get_world_poses()[0][idx].copy();q0=bodies.get_world_poses()[1][idx].copy();command('O')
    for _ in range(120):frame()
    q1=bodies.get_world_poses()[1][idx].copy();angle=2*np.degrees(np.arccos(np.clip(abs(np.dot(q0,q1)),0,1)))
    distance=float(np.linalg.norm(bodies.get_world_poses()[0][idx]-p0))
    report['tests'].append({'id':it['id'],'type':'joint_drive','rotation_deg':float(angle),'translation_m':distance,'responded':bool(distance>.005 if it['drive']=='linear' else angle>2),'finite':bool(np.isfinite(q1).all())})
    command('B')
   else:
    pos=bodies.get_world_poses()[0][idx].copy();command('U');pos1=bodies.get_world_poses()[0][idx].copy();np.testing.assert_allclose(pos1-pos,[0,0,.02],atol=1e-4);command('B');np.testing.assert_allclose(bodies.get_world_poses()[0][idx],pos,atol=1e-5);report['tests'].append({'id':it['id'],'type':'move_undo','passed':True})
  saved_state=statefile.read_bytes() if statefile.exists() else None
  try:
   before=snapshot();command('F5');command('R');command('F9');after=snapshot()
   np.testing.assert_allclose(before[0],after[0],atol=1e-5);np.testing.assert_allclose(before[1],after[1],atol=1e-5)
   report['save_restore_passed']=True
  finally:
   if saved_state is not None:statefile.write_bytes(saved_state)
   elif statefile.exists():statefile.unlink()
  (R/'artifacts/isaac_native').mkdir(exist_ok=True);(R/'artifacts/isaac_native'/f'{args.scene}{"_diagnostic" if args.diagnostic_no_collisions else ""}_validation.json').write_text(json.dumps(report,indent=2));print('NATIVE_VERIFIED',args.scene,len(items),flush=True)
  assert all(t.get('responded',t.get('passed',False)) for t in report['tests']), 'Native interaction check failed; see validation JSON'
  command('R')
 if args.render:
  sync_paused_visuals(start_p,start_q);app.update()
  out=R/'artifacts/isaac_native';out.mkdir(exist_ok=True)
  for name,k in [('overview','2'),('top','1'),('source','3')]:
   camera(k)
   if k=='3' and stage.GetPrimAtPath('/World/SourceCamera'):
    c=UsdGeom.Camera(stage.GetPrimAtPath('/World/SourceCamera'));aspect=c.GetHorizontalApertureAttr().Get()/c.GetVerticalApertureAttr().Get();view.resolution=(1440,round(1440/aspect))
   else:view.resolution=(1440,1080)
   for _ in range(100):app.update()
   cap=capture_viewport_to_file(view,str(out/f'{args.scene}_{name}.png'));wait(cap.wait_for_result(completion_frames=30));omni.kit.renderer_capture.acquire_renderer_capture_interface().wait_async_capture();print('NATIVE_RENDERED',args.scene,name,flush=True)
 elif not args.verify:
  window=ui.Window('Blender Master | Native PhysX',width=440,height=620)
  with window.frame:
   with ui.VStack(spacing=8):
    ui.Label(args.scene+' | Original USD + PhysX',height=25)
    label=ui.Label('',height=55,word_wrap=True)
    for row in [[('[ Previous','['),('Next ]',']'),('F focus','F')],[('O open','O'),('P close','P'),('-','-'),('+','=')],[('X- J','J'),('X+ L','L'),('Y- K','K'),('Y+ I','I')],[('Z- N','N'),('Z+ U','U'),('Yaw+ Q','Q'),('Yaw- E','E')],[('SPACE run/pause','SPACE'),('R reset','R')],[('B undo','B'),('F5 save','F5'),('F9 load','F9')],[('1 top','1'),('2 overview','2'),('3 Blender view','3'),('V ceiling','V')]]:
     with ui.HStack(height=35,spacing=4):
      for title,key in row:ui.Button(title,clicked_fn=lambda k=key:commands.append(k))
    ui.Label('Native PhysX joint drives and rigid bodies.\nObjects authored in the canonical Blender master.\nNo MuJoCo runtime. No robot policy.',height=80,word_wrap=True)
  inp=carb.input.acquire_input_interface();keyboard=omni.appwindow.get_default_app_window().get_keyboard()
  def callback(event,*_):
   if event.type==carb.input.KeyboardEventType.KEY_PRESS:
    name=str(event.input).split('.')[-1];commands.append({'LEFT_BRACKET':'[','RIGHT_BRACKET':']','MINUS':'-','EQUAL':'=','KEY_1':'1','KEY_2':'2','KEY_3':'3'}.get(name,name))
   return True
  sub=inp.subscribe_to_keyboard_events(keyboard,callback);n=0
  while app.is_running():
   while commands:
    try:command(commands.pop(0))
    except Exception as e:status=str(e)
   frame();n+=1
   if args.smoke_frames and n>=args.smoke_frames:break
  inp.unsubscribe_to_keyboard_events(keyboard,sub)
except Exception:
 traceback.print_exc();sys.stderr.flush();raise
finally:
 app.close()
