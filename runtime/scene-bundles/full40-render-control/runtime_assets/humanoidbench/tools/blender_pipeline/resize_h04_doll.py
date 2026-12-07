"""Reduce H04 bed doll by 30%, preserving its lowest world-space point."""
import bpy,shutil,json
from mathutils import Vector
from pathlib import Path
R=Path(__file__).resolve().parents[2]
for key in ('reference_apartment'):
 p=R/'source/blender_master'/f'{key}.blend'
 bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False)
 s=bpy.context.scene
 if s.get('hb_h04_doll_scale_070'):continue
 backup=R/'source/history/h04_doll_scale_070'/p.name;backup.parent.mkdir(parents=True,exist_ok=True)
 if not backup.exists():shutil.copy2(p,backup)
 root=next(o for o in s.objects if o.get('task_instance')=='H_doll_bed')
 meshes=[o for o in root.children_recursive if o.type=='MESH']
 def bottom():return min((o.matrix_world@Vector(v)).z for o in meshes for v in o.bound_box)
 bpy.context.view_layer.update();z=bottom()
 # Scale geometry and local offsets, leaving the physics body transform rigid.
 for child in root.children:
  child.location*=.7;child.scale*=.7
 bpy.context.view_layer.update();dz=z-bottom();root.location.z+=dz
 if 'grasp_local' in root:root['grasp_local']=[float(v)*.7 for v in root['grasp_local']]
 # Preserve user task poses while correcting support height.
 for prop in ('hb_task40_resets','hb_layout_overrides'):
  data=json.loads(s.get(prop,'{}'))
  for entry in data.values():
   poses=entry.get('poses',{}) if prop=='hb_layout_overrides' else entry
   if 'H_doll_bed' in poses:
    pose=poses['H_doll_bed']
    if isinstance(pose,dict) and 'pos' in pose:pose['pos'][2]+=dz
  s[prop]=json.dumps(data)
 s['hb_h04_doll_scale_070']=True
 bpy.context.view_layer.update();print(key,'bottom before/after',z,bottom(),'shift',dz,flush=True)
 bpy.ops.wm.save_as_mainfile(filepath=str(p))
