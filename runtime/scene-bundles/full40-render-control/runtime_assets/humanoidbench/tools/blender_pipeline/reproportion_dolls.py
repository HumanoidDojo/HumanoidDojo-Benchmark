"""Cancel continuum compression; resize all current dolls from their saved Blender state."""
import bpy,json
from pathlib import Path
from mathutils import Vector
R=Path(__file__).resolve().parents[2];report=[]
for key in ['reference_apartment','office','retail','factory']:
 path=R/'source/blender_master'/f'{key}.blend';bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False,use_scripts=False);s=bpy.context.scene;bpy.context.preferences.filepaths.save_version=0
 roots=[o for o in s.objects if o.get('sim_body') and str(o.get('task_instance','')).startswith('H_doll_') and not o.parent]
 if not roots or s.get('hb_doll_proportion_075_125'):continue
 if 'hb_volume_plush' in s:del s['hb_volume_plush']
 cage=bpy.data.objects.get('H_doll_floor_deform_cage')
 if cage:bpy.data.objects.remove(cage,do_unlink=True)
 for root in roots:
  meshes=[o for o in root.children_recursive if o.type=='MESH'];head=next(o for o in root.children if o.get('sim_body') and 'soft_head' in o.name)
  def bottom():return min((o.matrix_world@Vector(v)).z for o in meshes for v in o.bound_box)
  def size(ob):return list(ob.dimensions)
  bpy.context.view_layer.update();low=bottom();headmesh=next(o for o in head.children if o.name.endswith('_head'));torso=next(o for o in root.children if o.type=='MESH' and o.name.endswith('_body'));before={'head':size(headmesh),'body':size(torso)}
  for child in root.children:child.location*=1.25;child.scale*=1.25
  head.scale*=.75/1.25
  for field in ['grasp','grasp_local']:
   if field in root:root[field]=[float(v)*1.25 for v in root[field]]
  bpy.context.view_layer.update();dz=low-bottom();root.location.z+=dz;bpy.context.view_layer.update()
  for field in ['hb_task40_resets','hb_layout_overrides']:
   values=json.loads(s.get(field,'{}'))
   for entry in values.values():
    poses=entry.get('poses',{}) if field=='hb_layout_overrides' else entry
    if root['task_instance'] in poses:poses[root['task_instance']]['position'][2]+=dz
   s[field]=json.dumps(values)
  root['hb_deformation_model']='Rigid segmented surfaces with original joint compliance; volumetric compression disabled'
  report.append({'scene':key,'id':root['task_instance'],'before':before,'after':{'head':size(headmesh),'body':size(torso)},'support_z_before':low,'support_z_after':bottom(),'position_z_delta':dz})
 s['hb_doll_proportion_075_125']=True;bpy.ops.wm.save_as_mainfile(filepath=str(path))
out=R/'artifacts/doll_proportions';out.mkdir(exist_ok=True);(out/'authoring.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
