import bpy,json
from pathlib import Path
R=Path(__file__).resolve().parents[2];p=R/'source/blender_master/factory.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
if s.get('hb_factory_extra_180'):raise SystemExit('Already applied')
def bounds(name,lo,hi):
 o=bpy.data.objects[name];o.location=[(a+b)/2 for a,b in zip(lo,hi)];o.dimensions=[b-a for a,b in zip(lo,hi)]
bounds('East wall parts-table inset',(9.6,0,0),(9.76,4.2,4.25))
bounds('East wall L return',(9.6,4.2,0),(12.16,4.36,4.25))
bounds('East wall warehouse retained',(12,4.36,0),(12.16,9,4.25))
bounds('East inset skirting',(9.591,0,0),(9.609,4.2,.1))
bounds('East return skirting',(9.6,4.191,0),(12,4.209,.1))
bounds('East warehouse skirting',(11.991,4.2,0),(12.009,9,.1))
for name,zlo,zhi in [('Floor slab',-.16,0),('Ceiling',4.25,4.37)]:
 bounds(name+' front footprint',(0,0,zlo),(9.6,4.2,zhi));bounds(name+' rear footprint',(0,4.2,zlo),(12,9,zhi))
# The y=4.5 beam now belongs to the retained rear footprint.
for name in ['Roof beam','Concrete saw joint.005','Concrete saw joint.006']:
 o=bpy.data.objects[name];o.location.x=4.8;o.dimensions.x=9.6
bpy.data.objects['Roof beam.001'].location.x=6;bpy.data.objects['Roof beam.001'].dimensions.x=12
j=bpy.data.objects['Concrete saw joint.004'];j.location.y=6.6;j.dimensions.y=4.8
paint=bpy.data.objects['Main aisle paint'];paint.location.x=(.7+9.58)/2;paint.dimensions.x=9.58-.7
moved=[]
for o in s.objects:
 if o.get('sim_body') and not o.parent and str(o.get('task_instance','')).startswith('F30'):
  o.location.x-=1.8;moved.append(o['task_instance'])
for field in ['hb_task40_resets','hb_layout_overrides']:
 data=json.loads(s.get(field,'{}'))
 for entry in data.values():
  for name,pose in (entry.get('poses',{}) if field=='hb_layout_overrides' else entry).items():
   if name in moved and 'position' in pose:pose['position'][0]-=1.8
 s[field]=json.dumps(data)
s['hb_factory_extra_180']=True;s['hb_room_footprint_xy']=json.dumps([[0,0],[9.6,0],[9.6,4.2],[12,4.2],[12,9],[0,9]])
bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(p))
O=R/'artifacts/factory_layout_revision';(O/'wall_move.json').write_text(json.dumps({'wall_inset_m':2.4,'additional_inset_m':1.8,'transition_y_m':4.2,'transition_forward_m':.4,'unchanged':['warehouse partition','warehouse door','rear outer wall'],'footprint_xy':json.loads(s['hb_room_footprint_xy'])},indent=2))
(O/'table_move.json').write_text(json.dumps({'delta_m':[-2.4,0,0],'additional_delta_m':[-1.8,0,0],'objects':moved},indent=2))
