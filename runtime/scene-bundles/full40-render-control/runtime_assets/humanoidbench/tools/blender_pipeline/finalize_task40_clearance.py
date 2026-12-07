import bpy,sys
from pathlib import Path
from mathutils import Vector
R=Path(__file__).resolve().parents[2];key=sys.argv[1];p=R/'source/blender_master'/f'{key}.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
if key=='office':
 board=next(o for o in s.objects if o.get('task_instance')=='O05');bpy.context.view_layer.update();inv=board.matrix_world.inverted();candidates=[]
 for o in board.children_recursive:
  if o.type!='MESH' or o.get('hb_task40_created'):continue
  pts=[inv@o.matrix_world@Vector(v) for v in o.bound_box];lo=[min(v[i] for v in pts) for i in range(3)];hi=[max(v[i] for v in pts) for i in range(3)]
  if hi[0]-lo[0]>.6 and hi[2]-lo[2]>.6:candidates.append(lo[1])
 front=min(candidates)
 for o in s.objects:
  if str(o.get('task_instance','')).startswith('WB_MARK_'):o.location.y=front-.001
 print('WRITING_SURFACE',front)
else:
 lid=next(o for o in s.objects if o.get('task_instance')=='H_trash_lid');lid.location.y=.19;lid.location.z=.48
 for o in lid.children:
  if o.type=='MESH':o.location.y=-.19
lib=R/'asset_library/task40';props={o for o in s.objects if o.get('hb_task40_created')};bpy.data.libraries.write(str(lib/f'{key}_props.blend'),props,path_remap='ABSOLUTE',fake_user=True)
bpy.ops.wm.save_as_mainfile(filepath=str(p))
