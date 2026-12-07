"""Author eight unrestricted, trailed cart casters in the Blender master."""
import bpy,json
from pathlib import Path
R=Path(__file__).resolve().parents[2];p=R/'source/blender_master/factory.blend'
bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False)
bpy.context.preferences.filepaths.save_version=0
s=bpy.context.scene
O={o.get('task_instance',o.name):o for o in s.objects if o.get('sim_body')}
steel=bpy.data.materials.get('Caster zinc steel') or bpy.data.materials.new('Caster zinc steel');steel.diffuse_color=(.42,.46,.49,1);steel.use_nodes=True
bs=steel.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(.42,.46,.49,1);bs.inputs['Metallic'].default_value=.75;bs.inputs['Roughness'].default_value=.27
ex=json.loads(s.get('hb_contact_exclusions','[]'))
def box(parent,name,loc,size):
 bpy.ops.mesh.primitive_cube_add(size=1);o=bpy.context.object;o.name=name;o.parent=parent;o.location=loc;o.scale=size
 bpy.ops.object.transform_apply(location=False,rotation=False,scale=True);o.data.materials.append(steel);o['hb_no_collision']=True
for name in ['F05','F06']:
 for i in range(4):
  n=f'{name}_wheel_{i}';w=O[n];sw=O.get(n+'_swivel')
  if sw is None:
   sw=bpy.data.objects.new(n+'_swivel',None);s.collection.objects.link(sw);sw.parent=O[name];sw.location=w.location.copy();sw.location.x+=.018
   sw['sim_body']=True;sw['task_instance']=sw.name;sw['hb_body_id']=sw.name;sw['sim_joint']='hinge'
   w.parent=sw;w.location=(-.018,0,0)
  sw['axis']=(0,0,1);sw['limited']=False;sw['range']=(-180,180);sw['mass']=.08;sw['damping']=.0002;sw['frictionloss']=.00005;sw['hb_internal_joint']=True
  w['axis']=(0,1,0);w['limited']=False;w['hb_friction']=(1.1,.001,.00005)
  if [n,name] not in ex:ex.append([n,name])
  if not sw.get('hb_caster_fork'):
   box(sw,n+'_mount_plate',(0,0,.092),(.065,.065,.012))
   box(sw,n+'_swivel_bearing',(0,0,.077),(.04,.04,.018))
   for side in [-1,1]:box(sw,n+f'_fork_{side}',(-.018,side*.028,.032),(.018,.010,.072))
   box(sw,n+'_fork_bridge',(-.009,0,.065),(.04,.066,.012))
   sw['hb_caster_fork']=True
s['hb_contact_exclusions']=json.dumps(ex);s['hb_all_cart_casters']='F05/F06: four unrestricted z swivels and y axles per cart; 18mm trail'
bpy.ops.wm.save_as_mainfile(filepath=str(p))
