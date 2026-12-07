import bpy
from pathlib import Path
p=Path(__file__).resolve().parents[2]/'source/blender_master/office.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
if not s.get('hb_wilkhahn_floor_contact'):
 for o in s.objects:
  if o.get('task_instance') in ['S02','O07']:o.location.z=.00795
 s['hb_wilkhahn_floor_contact']=True;bpy.ops.wm.save_as_mainfile(filepath=str(p))
