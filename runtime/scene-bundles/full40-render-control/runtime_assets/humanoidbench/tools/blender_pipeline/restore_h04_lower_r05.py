import bpy,json
from pathlib import Path
from mathutils import Vector
R=Path(__file__).resolve().parents[2];report={}
for sc in ['reference_apartment','retail']:
 p=R/'source/blender_master'/f'{sc}.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
 if sc=='reference_apartment' and not s.get('hb_h04_normal_proportions'):
  r=next(o for o in s.objects if o.get('task_instance')=='H_doll_bed');meshes=[o for o in r.children_recursive if o.type=='MESH']
  def bottom():
   bpy.context.view_layer.update();return min((o.matrix_world@Vector(v)).z for o in meshes for v in o.bound_box)
  z=bottom()
  for child in r.children:
   child.location/=1.25;child.scale/=(.75 if 'soft_head' in child.name else 1.25)
  for key in ['grasp','grasp_local']:
   if key in r:r[key]=[v/1.25 for v in r[key]]
  r.location.z+=z-bottom();bpy.context.view_layer.update();s['hb_h04_normal_proportions']=True
  report['H04']={'head_relative_to_previous':1/.75,'body_relative_to_previous':1/1.25,'support_height':z,'position':list(r.location)}
 if sc=='retail' and not s.get('hb_r05_lower_5cm'):
  r=next(o for o in s.objects if o.get('task_instance')=='R05')
  for o in r.children_recursive:
   if o.type!='MESH':continue
   o.data=o.data.copy();world=o.matrix_world.copy();inv=world.inverted()
   for v in o.data.vertices:
    q=world@v.co;q.z=q.z-.05 if q.z>=.1 else q.z*.5;v.co=inv@q
   o.data.update()
  moved=[]
  for o in s.objects:
   if not o.get('sim_body') or o==r or o.parent:continue
   q=o.matrix_world.translation
   if 6.08<q.x<7.02 and 3.15<q.y<5.85 and q.z>.1:o.location.z-=.05;moved.append(o.get('task_instance',o.name))
  goals=json.loads(s.get('hb_task40_goals','{}'));g=goals['R05']['placement']['R05']
  for key in ['local_min','local_max']:g[key][2]-=.05
  s['hb_task40_goals']=json.dumps(goals)
  for field in ['hb_task40_resets','hb_layout_overrides']:
   d=json.loads(s.get(field,'{}'))
   for entry in d.values():
    for name,pose in (entry.get('poses',{}) if field=='hb_layout_overrides' else entry).items():
     if name in moved and 'position' in pose:pose['position'][2]-=.05
   s[field]=json.dumps(d)
  s['hb_r05_lower_5cm']=True;report['R05']={'drop_m':.05,'floor_anchored':True,'moved_stock':moved,'placement':g}
 bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(p))
o=R/'artifacts/h04_r05_revision';o.mkdir(exist_ok=True);(o/'authoring.json').write_text(json.dumps(report,indent=2));print(report)
