import bpy,json,sys
from pathlib import Path
from mathutils import Vector
R=Path(__file__).resolve().parents[2];key=sys.argv[1];p=R/'source/blender_master'/f'{key}.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
if key=='factory':
 for ob in list(s.objects):
  if ob.get('hb_task40_created'):
   bpy.data.objects.remove(ob,do_unlink=True)
 for ob in s.objects:
  if ob.get('task_instance')=='F11':ob['sim_body']=True;ob['sim_joint']='free';ob['mass']=.8;print('REUSED F11',ob.name)
if key in ['reference_apartment']:
 pedal=next(o for o in s.objects if o.get('task_instance')=='H_trash_pedal');pedal.location.z=.09;pedal['range']=(0,15)
 s['hb_equalities']=json.dumps([{'name':'trash_pedal_linkage','joint1':'H_trash_lid_joint','joint2':'H_trash_pedal_joint','polycoef':'0 6 0 0 0'}])
if key=='office':
 board=next(o for o in s.objects if o.get('task_instance')=='O05');bpy.context.view_layer.update();inv=board.matrix_world.inverted();front=min((inv@o.matrix_world@Vector(v)).y for o in board.children_recursive if o.type=='MESH' and not o.get('hb_task40_created') for v in o.bound_box)
 for o in s.objects:
  if str(o.get('task_instance','')).startswith('WB_MARK_'):o.location.y=front-.001;o.location.z+=.20
 print('BOARD FRONT',front)
# Save reusable authored task props, including materials and custom physics properties.
lib=R/'asset_library/task40';lib.mkdir(parents=True,exist_ok=True)
props={o for o in s.objects if o.get('hb_task40_created')};
if props:bpy.data.libraries.write(str(lib/f'{key}_props.blend'),props,path_remap='ABSOLUTE',fake_user=True)
bpy.ops.wm.save_as_mainfile(filepath=str(p))
