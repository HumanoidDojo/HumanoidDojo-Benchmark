import bpy
from pathlib import Path
p=Path(__file__).resolve().parents[2]/'source/blender_master/office.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False)
for o in bpy.context.scene.objects:
 n=str(o.get('task_instance',''))
 if n.startswith(('O07_wheel_','S02_wheel_')) and not n.endswith('swivel'):o['hb_contact_priority']=1
bpy.ops.wm.save_as_mainfile(filepath=str(p))
