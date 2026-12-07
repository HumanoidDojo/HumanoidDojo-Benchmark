"""H06 plush: restore original proportions, then scale all axes to 1.5x, authored in Blender."""
import bpy,json,shutil
from mathutils import Vector,Matrix
from pathlib import Path
R=Path(__file__).resolve().parents[2]
for key in ('reference_apartment'):
 p=R/'source/blender_master'/f'{key}.blend'
 bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
 if s.get('hb_h06_scale_150'):continue
 factors=(.75,.75,.5) if s.get('hb_h06_scale_223') else (1.5,1.5,1.5)
 backup=R/'source/history/h06_scale_150'/p.name;backup.parent.mkdir(parents=True,exist_ok=True)
 if not backup.exists():shutil.copy2(p,backup)
 root=next(o for o in s.objects if o.get('task_instance')=='H_doll_floor')
 meshes=[o for o in root.children_recursive if o.type=='MESH']
 def bottom():return min((o.matrix_world@Vector(v)).z for o in meshes for v in o.bound_box)
 def dimensions():
  pts=[root.matrix_world.inverted()@o.matrix_world@Vector(v) for o in meshes for v in o.bound_box]
  return [max(p[i] for p in pts)-min(p[i] for p in pts) for i in range(3)]
 bpy.context.view_layer.update();z=bottom();before=dimensions()
 for c in root.children:c.matrix_basis=Matrix.Diagonal((*factors,1))@c.matrix_basis
 if 'grasp' in root:root['grasp']=[float(v)*k for v,k in zip(root['grasp'],factors)]
 bpy.context.view_layer.update();dz=z-bottom();root.location.z+=dz
 for prop in ('hb_task40_resets','hb_layout_overrides'):
  data=json.loads(s.get(prop,'{}'))
  for entry in data.values():
   pose=(entry.get('poses',{}) if prop=='hb_layout_overrides' else entry).get('H_doll_floor')
   if pose:
    for field in ('position','pos'):
     if field in pose:pose[field][2]+=dz
  s[prop]=json.dumps(data)
 bpy.context.view_layer.update();after=dimensions();assert all(abs(a/b-k)<1e-4 for a,b,k in zip(after,before,factors))
 s['hb_h06_scale_150']=json.dumps({'before':before,'after':after,'relative_factors':factors,'original_scale':[1.5,1.5,1.5]})
 if 'hb_h06_scale_223' in s:del s['hb_h06_scale_223']
 print(key,s['hb_h06_scale_150'],'bottom',bottom(),flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(p))
