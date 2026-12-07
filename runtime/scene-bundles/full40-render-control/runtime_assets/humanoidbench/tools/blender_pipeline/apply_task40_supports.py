"""Save measured supported rest states back to Blender before engine exports."""
import bpy,json,re
from pathlib import Path
from mathutils import Matrix,Vector,Quaternion
R=Path(__file__).resolve().parents[2];data=json.loads((R/'artifacts/task40_detail_revision/supported_poses.json').read_text())
for key,poses in data.items():
 p=R/'source/blender_master'/f'{key}.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene;O={re.sub('[^A-Za-z0-9_]+','_',o.get('task_instance',o.name)):o for o in s.objects if o.get('sim_body')}
 for n,pose in poses['default'].items():
  o=O[n];o.matrix_world=Matrix.LocRotScale(Vector(pose['position']),Quaternion(pose['quaternion']),o.matrix_world.to_scale())
 resets=json.loads(s.get('hb_task40_resets','{}'))
 for task,objects in poses['resets'].items():resets.setdefault(task,{}).update(objects)
 s['hb_task40_resets']=json.dumps(resets);s['hb_support_revision']='passive settled poses authored 20261026b';bpy.ops.wm.save_as_mainfile(filepath=str(p))
