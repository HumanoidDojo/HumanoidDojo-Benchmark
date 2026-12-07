"""Translate the rightmost display table and its separately simulated stock together."""
import bpy,json
from pathlib import Path
R=Path(__file__).resolve().parents[2];p=R/'source/blender_master/factory.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
if s.get('hb_factory_parts_left_060'):raise SystemExit('Already applied')
moved=[]
for o in s.objects:
 if o.get('sim_body') and not o.parent and str(o.get('task_instance','')).startswith('F30'):
  o.location.x-=.6;moved.append(o.get('task_instance'))
for field in ['hb_task40_resets','hb_layout_overrides']:
 data=json.loads(s.get(field,'{}'))
 for entry in data.values():
  for name,pose in (entry.get('poses',{}) if field=='hb_layout_overrides' else entry).items():
   if name in moved and 'position' in pose:pose['position'][0]-=.6
 s[field]=json.dumps(data)
s['hb_factory_parts_left_060']=True;bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(p))
o=R/'artifacts/factory_layout_revision';o.mkdir(exist_ok=True);(o/'table_move.json').write_text(json.dumps({'delta_m':[-.6,0,0],'objects':moved},indent=2));print('Moved',len(moved),'bodies')
