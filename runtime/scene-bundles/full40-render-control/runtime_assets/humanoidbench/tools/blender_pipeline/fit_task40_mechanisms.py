import bpy,json,sys
from pathlib import Path
R=Path(__file__).resolve().parents[2];key=sys.argv[1];p=R/'source/blender_master'/f'{key}.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
get=lambda n:next(o for o in s.objects if o.get('task_instance')==n)
def cube(name,parent,pos,dim):
 if bpy.data.objects.get(name):return
 bpy.ops.mesh.primitive_cube_add(size=1);o=bpy.context.object;o.name=name;o.parent=parent;o.location=pos;o.scale=dim;o['hb_task40_created']=True;o.data.materials.append(bpy.data.materials['TASK_metal']);return o
trash=get('H_trash')
for o in trash.children:
 if o.type=='MESH' and 'end' in o.name and o.location.y<0:o.scale.z=.31;o.location.z=.305
cube('TASK_TRASH_INNER_FLOOR',trash,(0,0,.145),(.28,.29,.015))
# A visible shelf supports the fruit inside the authored refrigerator cavity.
if not bpy.data.objects.get('H_fruit_shelf'):
 o=bpy.data.objects.new('H_fruit_shelf',None);s.collection.objects.link(o);o['hb_task40_created']=True;o['sim_body']=True;o['task_instance']='H_fruit_shelf';o['hb_body_id']='H_fruit_shelf';o.location=(7.94,3.2,.45) if key=='reference_apartment' else (9.92,9.67,1.16);cube('TASK_FRUIT_SHELF',o,(0,0,0),(.36,.30,.015))
bpy.ops.wm.save_as_mainfile(filepath=str(p))
