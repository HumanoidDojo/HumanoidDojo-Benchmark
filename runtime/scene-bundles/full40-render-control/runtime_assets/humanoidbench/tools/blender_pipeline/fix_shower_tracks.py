import bpy
from pathlib import Path
from mathutils import Vector
R=Path(__file__).resolve().parents[2];p=R/'source/blender_master/reference_apartment.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False)
for o in bpy.context.scene.objects:
 if o.get('task_instance') in ['left_shower_door','right_shower_door'] and not o.get('hb_slide_track_offset'):
  m=o.matrix_world.copy();m.translation+=m.to_quaternion()@Vector((0,-.035,0));o.matrix_world=m;o['hb_slide_track_offset']=.035
bpy.context.view_layer.update();bpy.ops.wm.save_as_mainfile(filepath=str(p))
