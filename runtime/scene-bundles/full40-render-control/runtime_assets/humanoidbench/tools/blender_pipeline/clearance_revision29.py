import bpy,json
from pathlib import Path
R=Path(__file__).resolve().parents[2]
for key in ['office','retail','factory','reference_apartment']:
 p=R/'source/blender_master'/f'{key}.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
 if s.get('hb_rev29_clearance'):continue
 O={o.get('task_instance',o.name):o for o in s.objects if o.get('sim_body')};res=json.loads(s.get('hb_task40_resets','{}'));sp=json.loads(s.get('hb_task40_robot_spawns','{}'))
 if key=='office':
  O['S02'].location.z=.008;O['O09'].location.z+=.008;O['O16'].location.x+=.008;sp['O05'].update(xy=[3.15,2.30],yaw=3.141592653589793)
 elif key=='retail':
  for n,o in O.items():
   if n.startswith('SHOP_STOCK_'):o.location.z+=.003
  o=O['SHOP_STOCK_009']
  for c in list(o.children_recursive):bpy.data.objects.remove(c,do_unlink=True)
  bpy.data.objects.remove(o,do_unlink=True)
  res['R10']['R21']['position']=[4.04,1.67,.0261]
 elif key=='factory':
  for n in ['S21_0.6','S21_1.15']:O[n].location.y=5.64
 else:
  O['H_trash_lid'].location.z=.503;O['H_trash_pedal'].location.z=.04
  if key=='three_bedroom_v10':O['H_fruit'].location.z=1.178;O['H_doll_large'].location.x=6.8
 s['hb_task40_resets']=json.dumps(res);s['hb_task40_robot_spawns']=json.dumps(sp);s['hb_rev29_clearance']=True;bpy.ops.wm.save_as_mainfile(filepath=str(p))
