"""Shrink the shared H06/H09 compliant plush to 70%, with feet on the same seat."""
import bpy,json
from mathutils import Vector
from pathlib import Path
R=Path(__file__).resolve().parents[2];p=R/'source/blender_master/reference_apartment.blend'
bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);bpy.context.preferences.filepaths.save_version=0;s=bpy.context.scene
if s.get('hb_shared_plush_scale070'):raise SystemExit('Already applied')
root=next(o for o in s.objects if o.get('task_instance')=='H_doll_floor');parts=[root]+[o for o in root.children_recursive if o.get('sim_body')];meshes=[o for o in root.children_recursive if o.type=='MESH']
def low():return min((o.matrix_world@Vector(v)).z for o in meshes for v in o.bound_box)
bpy.context.view_layer.update();bottom=low();factor=.7
for o in root.children:o.location*=factor;o.scale*=factor
for o in parts:
 if 'mass' in o:o['mass']=float(o['mass'])*factor**3
 for key in ['grasp','grasp_local']:
  if key in o:o[key]=[float(v)*factor for v in o[key]]
 if 'stiffness' in o:o['stiffness']=float(o['stiffness'])*factor**4
 if 'damping' in o:o['damping']=float(o['damping'])*factor**4.5
 if 'frictionloss' in o:o['frictionloss']=float(o['frictionloss'])*factor**4
if 'hb_plush_total_mass' in root:root['hb_plush_total_mass']=float(root['hb_plush_total_mass'])*factor**3
bpy.context.view_layer.update();dz=bottom-low();root.location.z+=dz
for key in ['hb_task40_resets','hb_layout_overrides']:
 data=json.loads(s.get(key,'{}'))
 for entry in data.values():
  poses=entry.get('poses',{}) if key=='hb_layout_overrides' else entry
  if 'H_doll_floor' in poses:poses['H_doll_floor']['position'][2]+=dz
 s[key]=json.dumps(data)
meta=json.loads(s.get('hb_compliant_plush_v1','[]'))
for row in meta:
 if row['id']=='H_doll_floor':row['mass_kg']*=factor**3;row['linear_scale']*=factor
s['hb_compliant_plush_v1']=json.dumps(meta);s['hb_shared_plush_scale070']=True
bpy.context.view_layer.update();print('bottom',bottom,low(),'mass',root.get('hb_plush_total_mass'));bpy.ops.wm.save_as_mainfile(filepath=str(p))
