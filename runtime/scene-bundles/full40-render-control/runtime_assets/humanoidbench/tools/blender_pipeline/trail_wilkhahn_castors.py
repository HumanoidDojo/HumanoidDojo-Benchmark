import bpy
from pathlib import Path
p=Path(__file__).resolve().parents[2]/'source/blender_master/office.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
if not s.get('hb_wilkhahn_trail'):
 for o in s.objects:
  n=str(o.get('task_instance',''))
  if n.startswith(('O07_wheel_','S02_wheel_')) and n.endswith('_swivel'):
   o.location.y-=.020
   for c in o.children:
    if c.get('sim_body'):c.location.y+=.020
    elif c.type=='MESH':
     for v in c.data.vertices:v.co.y+=.020
 s['hb_wilkhahn_trail']=True;bpy.ops.wm.save_as_mainfile(filepath=str(p))
