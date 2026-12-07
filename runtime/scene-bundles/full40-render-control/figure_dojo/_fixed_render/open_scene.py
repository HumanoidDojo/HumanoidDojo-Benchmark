"""Launch a saved Figure Dojo scene with the shared verified rendering profile."""
import os,json,asyncio,argparse,time
from pathlib import Path
parser=argparse.ArgumentParser()
parser.add_argument('scene',choices=['reference_apartment','office','factory','retail'])
parser.add_argument('--task',help='Task ID, for example I04 or R10')
parser.add_argument('--aligned',action='store_true',help='Compatibility alias for the same recorded task scene')
parser.add_argument('--parts-layout',choices=['new','bins'],help='Factory parts-area arrangement')
parser.add_argument('--frame',type=int,default=0,help='Recorded output frame (25 fps), for --task')
a=parser.parse_args()
ROOT=Path(__file__).resolve().parent
scene=json.loads((ROOT/'scenes.json').read_text())[a.scene]
for key in ('fixed_scene','profile','task_directory'):
 if key in scene:scene[key]=str((ROOT/scene[key]).resolve())
if a.task:
 task_stage=(Path(scene['task_directory'])/(a.task.upper()+'_replay.usda')) if scene.get('task_directory') else Path(scene['fixed_scene']).parent/('benchmark_aligned_20261127' if a.aligned else 'benchmark_replays')/(a.task.upper()+('_aligned.usda' if a.aligned else '_replay.usda'))
 if not task_stage.exists():raise FileNotFoundError(task_stage)
 scene={**scene,'fixed_scene':str(task_stage),'camera':'/World/ExoFollow'}
os.environ['OMNI_KIT_ACCEPT_EULA']='YES'
from isaacsim import SimulationApp
app=SimulationApp({'headless':False,'renderer':'PathTracing','width':1440,'height':900,'window_width':1800,'window_height':1100,'multi_gpu':False,'samples_per_pixel_per_frame':4,'extra_args':['--/app/useFabricSceneDelegate=false']})
try:
 import omni.usd,omni.ui as ui
 from pxr import UsdGeom,UsdRender
 from omni.kit.viewport.utility import get_active_viewport
 from profile_runtime import apply_profile
 def wait(coro):
  task=asyncio.ensure_future(coro)
  while not task.done():app.update()
  return task.result()
 result=wait(omni.usd.get_context().open_stage_async(scene['fixed_scene']))
 if not result[0]:raise RuntimeError(result)
 stage=omni.usd.get_context().get_stage();stage.SetEditTarget(stage.GetSessionLayer())
 parts=stage.GetPrimAtPath('/World').GetVariantSets().GetVariantSet('PartsLayout')
 if a.parts_layout and parts:parts.SetVariantSelection('NewParts_I01_I03' if a.parts_layout=='new' else 'Bins_I04_I08')
 viewport=get_active_viewport()
 # Profile is embedded in each saved USD, so the scene records its exact conditions.
 profile=json.loads(stage.GetRootLayer().customLayerData['fixedRenderProfile'])
 if a.task:
  from task_runtime import RecordedTask,task_profile
  import omni.timeline,carb
  carb.settings.get_settings().set('/app/asyncRendering',False)
  omni.timeline.get_timeline_interface().pause()
  profile=task_profile(a.task.upper(),a.scene)
  recorded_task=RecordedTask(stage,a.task.upper())
  print('RECORDED_TASK_STATE',recorded_task.apply(a.frame),flush=True)
 apply_profile(stage,viewport,profile)
 viewport.camera_path=scene['camera']
 cameras=[p for p in stage.Traverse() if p.IsA(UsdGeom.Camera) and ('/ReviewCameras/' in str(p.GetPath()) or '/FactoryCameras/' in str(p.GetPath()) or '/Lighting/Cameras/' in str(p.GetPath()) or '/FixedViews/' in str(p.GetPath()) or str(p.GetPath())==scene['camera'])]
 saved={str(p.GetPath()):UsdGeom.Xformable(p).GetLocalTransformation() for p in cameras}
 def choose(path):
  UsdGeom.Xformable(stage.GetPrimAtPath(path)).MakeMatrixXform().Set(saved[path])
  viewport.camera_path=path
 def choose_parts(name):
  task_variant=stage.GetPrimAtPath('/World').GetVariantSets().GetVariantSet('TaskScene')
  if task_variant:task_variant.SetVariantSelection('Unified')
  parts.SetVariantSelection(name)
 panel=ui.Window('Fixed scene views',width=300,height=320)
 with panel.frame:
  with ui.VStack(spacing=6):
   ui.Label(f"{profile['resolution'][0]} x {profile['resolution'][1]} | 4 spp | DOF off",height=25)
   ui.Button('Fixed overview (20 mm)',height=30,clicked_fn=lambda:choose(scene['camera']))
   if parts and not a.task:
    ui.Button('New parts area',height=28,clicked_fn=lambda:choose_parts('NewParts_I01_I03'))
    ui.Button('Bins area',height=28,clicked_fn=lambda:choose_parts('Bins_I04_I08'))
   for p in cameras:
    path=str(p.GetPath())
    if path!=scene['camera']:ui.Button(p.GetName(),height=28,clicked_fn=lambda path=path:choose(path))
 if a.task:
  for _ in range(60):app.update()
 print('FIXED_PROFILE_READY',a.scene,scene['fixed_scene'],flush=True)
 while app.is_running():
  app.update();time.sleep(.01)
except Exception:
 import traceback;traceback.print_exc()
finally:app.close()
