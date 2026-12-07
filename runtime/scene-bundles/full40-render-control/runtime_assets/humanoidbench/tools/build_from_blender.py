"""Build both simulation engines from saved Blender masters; no runtime pose bridge."""
from pathlib import Path
import argparse,subprocess,sys,os
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from humanoidbench.live_reload import publish
R=Path(__file__).resolve().parents[1];keys=['office','retail','factory','reference_apartment']
p=argparse.ArgumentParser(description=__doc__);p.add_argument('scene',choices=['all']+keys,nargs='?',default='all');p.add_argument('--skip-bake',action='store_true',help='Reuse verified material bakes after geometry-only edits');p.add_argument('--render',action='store_true');args=p.parse_args()
def run(exe,script,*arguments):subprocess.run([str(R/exe),str(R/script),*arguments],cwd=R,check=True)
run('.blender-venv/bin/python','tools/extract_blender_looks.py')
run('.venv/bin/python','tools/blender_pipeline/bake_isaac_agx.py')
for key in keys if args.scene=='all' else [args.scene]:
 assert (R/'source/blender_master'/f'{key}.blend').exists()
 # First export refreshes the material catalog for newly authored assets.
 run('.blender-venv/bin/python','tools/blender_pipeline/export_master.py',key)
 if not args.skip_bake:
  run('.blender-venv/bin/python','tools/bake_original_materials.py',key)
  run('.blender-venv/bin/python','tools/blender_pipeline/export_master.py',key)
 run('.venv/bin/python','tools/blender_pipeline/build_native.py',key)
 run('.venv/bin/python','tools/blender_pipeline/compile_volume_plush.py',key)
 run('.venv/bin/python','tools/blender_pipeline/attach_robot.py',key)
 run('.venv/bin/python','tools/build_dual_render.py',key)
 # Publish only after both MuJoCo variants load and all engine exports finish.
 from humanoidbench.env import SceneEnv
 for robot in (False,True):
  with SceneEnv(key,robot=robot):pass
 if not os.environ.get('HB_DEFER_RELOAD'):publish(R,key)
 if args.render:
  run('.blender-venv/bin/python','tools/blender_pipeline/render_master.py',key)
  run('.isaac-venv/bin/python','isaac_native_view.py',key,'--render')
print('Built Blender -> MuJoCo + native Isaac:',args.scene)
