"""MuJoCo physics + Isaac Sim RTX rendering, using the Blender-authoritative scenes."""
import argparse,asyncio,json,os,time,sys
from pathlib import Path
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__);p.add_argument('scene',choices=['office','retail','factory','reference_apartment']);p.add_argument('--robot',action='store_true');p.add_argument('--layout',action='store_true');p.add_argument('--task');p.add_argument('--controller',choices=['none','wbc'],default='none');p.add_argument('--render',action='store_true');p.add_argument('--verify',action='store_true');p.add_argument('--realtime',action='store_true');p.add_argument('--render-hz',type=float,default=30);p.add_argument('--smoke-frames',type=int,default=0);args=p.parse_args()
os.environ['OMNI_KIT_ACCEPT_EULA']='YES'
from isaacsim import SimulationApp
app=SimulationApp({'extra_args':['--/app/useFabricSceneDelegate=false'],'headless':args.render or args.verify,'renderer':'RayTracedLighting' if args.realtime else 'PathTracing','width':1200,'height':900})
import carb,carb.input,omni.usd,omni.ui as ui,omni.appwindow,omni.timeline
from pxr import UsdGeom,Gf
from omni.kit.viewport.utility import get_active_viewport,capture_viewport_to_file
import omni.kit.renderer_capture
from humanoidbench.dual_engine import DualEngine
from humanoidbench.interaction import Interaction
from humanoidbench.layout import LayoutEditor
from humanoidbench.layout_preview import Receiver
from humanoidbench.live_reload import Watcher,take_view,keep_view
settings=carb.settings.get_settings();settings.set('/app/asyncRendering',False);settings.set('/omni/replicator/asyncRendering',False);settings.set('/exts/isaacsim.core.throttling/enable_async',False);settings.set('/app/viewport/grid/enabled',False);settings.set('/rtx/pathtracing/spp',4);settings.set('/rtx/pathtracing/totalSpp',128)
def wait(coro):
 task=asyncio.ensure_future(coro)
 while not task.done():app.update()
 return task.result()
engine=None;reload_requested=False
watcher=Watcher(R,args.scene);saved_view=take_view('dual',args.scene)
try:
 wait(omni.usd.get_context().open_stage_async(str(R/'isaac_assets'/args.scene/'dual_render.usdc')))
 timeline=omni.timeline.get_timeline_interface();timeline.stop()
 stage=omni.usd.get_context().get_stage();engine=DualEngine(args.scene,stage,robot=args.robot or bool(args.task) or args.controller=='wbc',task=args.task,render_hz=args.render_hz);env=engine.env;controls=Interaction(env);layout=LayoutEditor(env);layout.active=False;layout.scope=saved_view.get('scope',layout.scope)
 receiver=Receiver(env)
 if args.controller=='wbc':engine.enable_wbc()
 view=get_active_viewport();view.camera_path='/World/Camera';view.resolution=(1200,900)
 looks=json.loads((R/'isaac_assets/source_looks.json').read_text())[args.scene];cal=looks.get('render_calibration',{}).get('isaac',{})
 if cal.get('ocio_config'):
  settings.set('/rtx/post/tonemap/ocio/cfgFilePath',str((R/cal['ocio_config']).with_name('isaac_agx.ocio')));settings.set('/rtx/post/tonemap/ocio/currentDisplay','sRGB');settings.set('/rtx/post/tonemap/ocio/currentView',looks['view']['transform']);settings.set('/rtx/post/tonemap/ocio/currentLook','');settings.set('/rtx/post/tonemap/ocio/enabled',True);settings.set('/rtx/background/source/type',2);settings.set('/rtx/background/source/color',[.65,.65,.65])
 ceilings=[UsdGeom.Imageable(pr) for pr in stage.Traverse() if pr.GetTypeName()=='Xform' and any(t in pr.GetName().lower() for t in ('ceiling','roof_beam'))]
 for c in ceilings:c.MakeInvisible()
 commands=[];running=False;status='Paused | MuJoCo physics -> Isaac RTX';window=None;label=None
 statefile=R/'artifacts/states'/f"dual_{args.scene}_{args.task or 'free'}_{int(env.robot)}.npz"
 def camera(key):
  if key=='3' and stage.GetPrimAtPath('/World/SourceCamera'):
   view.camera_path='/World/SourceCamera'
   for c in ceilings:c.MakeVisible()
   return
  for c in ceilings:c.MakeInvisible()
  x,y=env.size[:2];target=Gf.Vec3d(x/2,y/2,.4);eye=target+Gf.Vec3d(2,-max(x,y)*.55,max(x,y)*1.9);up=Gf.Vec3d(0,0,1)
  if key=='1':eye=target+Gf.Vec3d(0,0,max(x,y)*2.1);up=Gf.Vec3d(0,1,0)
  if key=='F' and (layout.selected if layout.active else controls.selected):target=Gf.Vec3d(*map(float,env.data.xpos[(layout.selected if layout.active else controls.selected)[2]]));eye=target+Gf.Vec3d(2,-2,2)
  UsdGeom.Xformable(stage.GetPrimAtPath('/World/Camera')).GetOrderedXformOps()[0].Set(Gf.Matrix4d().SetLookAt(eye,target,up).GetInverse());view.camera_path='/World/Camera'
 def command(k):
  global running,status,reload_requested
  if receiver.base is not None and k not in ['1','2','3','F','V','H','F10']:
   status='Live MuJoCo layout preview; control edits in the MuJoCo window.';return
  if k.startswith('SELECT:') or k in ['F6','TAB','DELETE','F8','J','L','K','I','N','U','Q','E','B']:
   status='Edit layout in MuJoCo; this window mirrors previews and saved updates.';return
  if k.startswith('SELECT:'):
   if not layout.active:layout.active=True;layout.base=layout.capture()
   running=False;layout.command(k);status='Selected '+layout.selected[0];engine.sync();return
  if k=='F10':
   if layout.process and layout.process.poll() is None:raise ValueError('Wait for export to finish')
   reload_requested=True;return
  if k=='F6':
   if layout.active and (layout.changes['poses'] or layout.changes['deleted']):raise ValueError('F8 save / R discard / B undo before leaving layout mode')
   layout.active=not layout.active
   if layout.active:layout.base=layout.capture()
   running=False;status='Layout: TAB scope / DELETE / F8 save source / F10 reload';return
  if layout.active and k not in ['1','2','3','F','V','H']:
   running=False;layout.command(k);status=layout.status();engine.sync();return
  if k.startswith('WBC_') and engine.controller:
   velocity={'WBC_FORWARD':(.15,0,0),'WBC_BACK':(-.1,0,0),'WBC_LEFT':(0,0,.2),'WBC_RIGHT':(0,0,-.2),'WBC_STOP':(0,0,0)}[k];engine.controller.set_velocity(*velocity);running=True;status='WBC command '+str(velocity)
  elif k=='SPACE':running=not running;controls.undo.clear()
  elif k=='R':engine.reset();controls.undo.clear();running=False
  elif k=='T':controls.toggle()
  elif k in ['[',']']:controls.cycle(-1 if k=='[' else 1)
  elif k=='B':controls.revert();running=False
  elif k=='F5':statefile.parent.mkdir(parents=True,exist_ok=True);env.save_state(statefile);status='Saved MuJoCo state'
  elif k=='F9':env.load_state(statefile);running=False;controls.undo.clear();engine.remainder=0.;status='Restored MuJoCo state'
  elif k in ['1','2','3','F']:camera(k)
  elif k=='V':
   for c in ceilings:c.GetVisibilityAttr().Set('inherited' if c.GetVisibilityAttr().Get()=='invisible' else 'invisible')
  elif k=='H' and window:window.visible=not window.visible
  elif controls.edit(k):running=False;status='Paused MuJoCo pose edit (not a robot action)'
  engine.sync()
 def frame():
  global running
  if receiver.poll():running=False
  if timeline.is_playing():timeline.stop() # Kit Play must never start a second physics engine.
  if running:engine.step()
  else:engine.sync()
  app.update()
  if layout.process:status_text=layout.status()
  else:status_text=status
  chosen=layout.selected if layout.active else controls.selected
  if label:label.text=f"{chosen[0] if chosen else 'none'} | {('layout/'+layout.scope) if layout.active else controls.mode}\nMuJoCo t={env.data.time:.3f}s | {'RUN' if running else 'PAUSED'}\n{status_text}"
 camera('2')
 if saved_view:
  prim=stage.GetPrimAtPath(saved_view['camera_path'])
  if prim:
   UsdGeom.Xformable(prim).MakeMatrixXform().Set(Gf.Matrix4d(*saved_view['matrix']))
   view.camera_path=saved_view['camera_path']
 out=R/'artifacts/dual_engine';out.mkdir(exist_ok=True)
 if args.verify:
  import numpy as np,mujoco
  report={'scene':args.scene,'task':args.task,'robot':env.robot,'physics':'MuJoCo','render':'Isaac RTX','timeline_stopped':not timeline.is_playing(),'tests':[]}
  for mode in ['doors','objects']:
   controls.mode=mode
   for i in range(len(controls.groups[mode])):
    controls.index=i;command('O' if mode=='doors' else 'U');app.update();err=engine.pose_error();assert err['position_m']<1e-5 and err['rotation_rad']<1e-5;report['tests'].append({'item':controls.selected[0],'operation':mode,**err});command('B')
  if env.robot:
   for j in range(env.model.njnt):
    if env.model.joint(j).name.startswith('g1_') and env.model.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE:env.data.qpos[env.model.jnt_qposadr[j]]+=.1
   engine.sync();app.update();report['robot_joint_pose_error']=engine.pose_error();assert report['robot_joint_pose_error']['rotation_rad']<1e-5
  engine.reset()
  for _ in range(12):engine.step();app.update()
  report['dynamic_pose_error']=engine.pose_error();report['sim_time']=float(env.data.time);assert report['dynamic_pose_error']['position_m']<1e-5 and np.isfinite(env.data.qpos).all();assert not timeline.is_playing()
  engine.reset();report['reset_pose_error']=engine.pose_error();report['physx_steps']=0
  (out/f'{args.scene}_validation.json').write_text(json.dumps(report,indent=2));print('DUAL_VERIFIED',args.scene,flush=True)
 if args.render:
  engine.reset()
  for _ in range(80):app.update()
  cap=capture_viewport_to_file(view,str(out/f'{args.scene}.png'));wait(cap.wait_for_result(completion_frames=20));omni.kit.renderer_capture.acquire_renderer_capture_interface().wait_async_capture();(out/f'{args.scene}_frame.json').write_text(json.dumps({'scene':args.scene,'task':args.task,'robot':env.robot,'frame_id':engine.frame_id,'sim_time':engine.synced_time,'physics':'MuJoCo','renderer':'Isaac RTX','render_only':True},indent=2));print('DUAL_RENDERED',args.scene,flush=True)
 if not args.render and not args.verify:
  window=ui.Window('MuJoCo Physics + Isaac RTX',width=480,height=760)
  with window.frame:
   with ui.VStack(spacing=7):
    ui.Label(args.scene+' | '+(args.task or 'free inspection'),height=25);label=ui.Label('',height=85,word_wrap=True)
    ui.Label('布局请在 MuJoCo 窗口中编辑；这里自动同步预览与保存结果。',height=50,word_wrap=True)
    for row in [[('SPACE run/pause','SPACE'),('R reset','R')],[('1 top','1'),('2 overview','2'),('3 Blender','3'),('F focus','F')],[('V ceiling','V'),('F10 Reload','F10')]]:
     with ui.HStack(height=34,spacing=3):
      for text,key in row:ui.Button(text,clicked_fn=lambda k=key:commands.append(k))
    if engine.controller:
     with ui.HStack(height=34,spacing=3):
      for text,key in [('Walk +','WBC_FORWARD'),('Back','WBC_BACK'),('Turn L','WBC_LEFT'),('Turn R','WBC_RIGHT'),('Stand','WBC_STOP')]:ui.Button(text,clicked_fn=lambda k=key:commands.append(k))
    ui.Label('Physics: MuJoCo only. Rendering: Isaac RTX.\nPose edits pause physics. WBC optional; tasks are not auto-planned.\nTask: '+(env.task['instruction'] if env.task else 'none'),height=90,word_wrap=True)
  inp=carb.input.acquire_input_interface();keyboard=omni.appwindow.get_default_app_window().get_keyboard()
  def callback(event,*_):
   if event.type==carb.input.KeyboardEventType.KEY_PRESS:
    name=str(event.input).split('.')[-1];commands.append({'LEFT_BRACKET':'[','RIGHT_BRACKET':']','MINUS':'-','EQUAL':'=','KEY_1':'1','KEY_2':'2','KEY_3':'3'}.get(name,name))
   return True
  subscription=inp.subscribe_to_keyboard_events(keyboard,callback);count=0
  print('LIVE_RELOAD_READY',args.scene,flush=True)
  while app.is_running() and not reload_requested:
   start=time.monotonic()
   while commands:
    try:command(commands.pop(0))
    except (ValueError,OSError) as exc:status=str(exc)
   frame();count+=1
   if watcher.poll(layout):reload_requested=True
   if reload_requested:
    prim=stage.GetPrimAtPath(view.camera_path)
    mat=UsdGeom.Xformable(prim).GetLocalTransformation()
    keep_view('dual',args.scene,camera_path=str(view.camera_path),matrix=[float(mat[i][j]) for i in range(4) for j in range(4)],layout=layout.active,scope=layout.scope)
    print('AUTO/REQUESTED RELOAD: loading completed dual-engine export',flush=True)
   if args.smoke_frames and count>=args.smoke_frames:break
   time.sleep(max(0,1/args.render_hz-(time.monotonic()-start)))
  inp.unsubscribe_to_keyboard_events(keyboard,subscription)
finally:
 if engine:engine.close()
 app.close()

if reload_requested:os.execv(sys.executable,[sys.executable,*sys.argv])
