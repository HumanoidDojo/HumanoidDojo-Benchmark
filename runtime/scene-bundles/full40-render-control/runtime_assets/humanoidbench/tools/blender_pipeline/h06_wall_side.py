"""Move shared H06/H09 plush and its support together beside the bedroom wall."""
import bpy,json,math
from pathlib import Path
R=Path(__file__).resolve().parents[2];p=R/'source/blender_master/reference_apartment.blend'
bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);bpy.context.preferences.filepaths.save_version=0;s=bpy.context.scene
O={o.get('task_instance'):o for o in s.objects if o.get('sim_body')}
for n in ['H_doll_floor','H06_fabric_ottoman']:O[n].location.x=1.35;O[n].location.y=6.87
for key in ['hb_task40_resets','hb_layout_overrides']:
 data=json.loads(s.get(key,'{}'))
 for item in data.values():
  poses=item.get('poses',{}) if key=='hb_layout_overrides' else item
  for n in ['H_doll_floor','H06_fabric_ottoman']:
   if n in poses:poses[n]['position'][0]=1.35;poses[n]['position'][1]=6.87
 s[key]=json.dumps(data)
sp=json.loads(s['hb_task40_robot_spawns'])
for t in ['H06','H09']:sp[t]={'xy':[1.35,7.5],'yaw':-math.pi/2,'operation_side':'facing door-side wall by front bedside cabinet'}
s['hb_task40_robot_spawns']=json.dumps(sp);bpy.ops.wm.save_as_mainfile(filepath=str(p))
