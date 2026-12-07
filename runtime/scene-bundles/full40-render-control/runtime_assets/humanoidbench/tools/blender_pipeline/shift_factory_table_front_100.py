import bpy,json
from pathlib import Path
R=Path(__file__).resolve().parents[2];p=R/'source/blender_master/factory.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
if s.get('hb_factory_table_front100_wall50'):raise SystemExit('Already applied')
def bounds(name,lo,hi):
 o=bpy.data.objects[name];o.location=[(a+b)/2 for a,b in zip(lo,hi)];o.dimensions=[b-a for a,b in zip(lo,hi)]
bounds('East wall parts-table inset',(9.6,0,0),(9.76,3.7,4.25));bounds('East wall L return',(9.6,3.7,0),(12.16,3.86,4.25));bounds('East wall warehouse retained',(12,3.86,0),(12.16,9,4.25))
bounds('East inset skirting',(9.591,0,0),(9.609,3.7,.1));bounds('East return skirting',(9.6,3.691,0),(12,3.709,.1));bounds('East warehouse skirting',(11.991,3.7,0),(12.009,9,.1))
for name,zlo,zhi in [('Floor slab',-.16,0),('Ceiling',4.25,4.37)]:
 bounds(name+' front footprint',(0,0,zlo),(9.6,3.7,zhi));bounds(name+' rear footprint',(0,3.7,zlo),(12,9,zhi))
o=bpy.data.objects['Concrete saw joint.004'];o.location.y=6.35;o.dimensions.y=5.3
moved=[]
for o in s.objects:
 if o.get('sim_body') and not o.parent and str(o.get('task_instance','')).startswith('F30'):
  o.location.y-=1.;moved.append(o['task_instance'])
for field in ['hb_task40_resets','hb_layout_overrides']:
 data=json.loads(s.get(field,'{}'))
 for entry in data.values():
  for name,pose in (entry.get('poses',{}) if field=='hb_layout_overrides' else entry).items():
   if name in moved and 'position' in pose:pose['position'][1]-=1.
 s[field]=json.dumps(data)
s['hb_factory_table_front100_wall50']=True;s['hb_room_footprint_xy']=json.dumps([[0,0],[9.6,0],[9.6,3.7],[12,3.7],[12,9],[0,9]])
bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(p))
O=R/'artifacts/factory_layout_revision';(O/'wall_move.json').write_text(json.dumps({'wall_inset_m':2.4,'transition_y_m':3.7,'additional_transition_forward_m':.5,'unchanged':['warehouse partition','warehouse door','rear outer wall'],'footprint_xy':json.loads(s['hb_room_footprint_xy'])},indent=2));(O/'table_move.json').write_text(json.dumps({'total_delta_m':[-2.4,-1,0],'latest_delta_m':[0,-1,0],'objects':moved},indent=2))
