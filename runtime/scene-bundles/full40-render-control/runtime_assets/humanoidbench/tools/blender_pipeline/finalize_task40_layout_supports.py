import bpy,json,math
from mathutils import Matrix,Vector,Quaternion
from pathlib import Path
R=Path(__file__).resolve().parents[2]
for key in ['factory','reference_apartment']:
 p=R/'source/blender_master'/f'{key}.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
 O={o.get('task_instance',o.name):o for o in s.objects if o.get('sim_body')}
 if key=='factory':
  for n,pose in json.loads((R/'artifacts/task40_layout_revision/settled_display.json').read_text()).items():
   o=O[n];scale=o.matrix_world.to_scale();o.matrix_world=Matrix.LocRotScale(Vector(pose['position']),Quaternion(pose['quaternion']),scale)
 else:
  pos=[.45,3.32,.9] if key=='reference_apartment' else [4.72,7.15,.9];O['H_soap'].location=pos
  r=json.loads(s['hb_task40_resets']);r['H03']['H_soap']['position']=pos;s['hb_task40_resets']=json.dumps(r)
 bpy.ops.wm.save_as_mainfile(filepath=str(p))
