"""Inset only the east wall beside the parts table; preserve the warehouse rear."""
import bpy,json
from pathlib import Path
R=Path(__file__).resolve().parents[2];p=R/'source/blender_master/factory.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
if s.get('hb_factory_east_L_wall'):raise SystemExit('Already applied')
def box(source,name,lo,hi):
 o=source.copy();o.data=source.data.copy();s.collection.objects.link(o);o.name=name;o.location=[(a+b)/2 for a,b in zip(lo,hi)];o.dimensions=[b-a for a,b in zip(lo,hi)];return o
wall=bpy.data.objects['East wall'];box(wall,'East wall parts-table inset',(11.4,0,0),(11.56,4.6,4.25));box(wall,'East wall L return',(11.4,4.6,0),(12.16,4.76,4.25));box(wall,'East wall warehouse retained',(12,4.76,0),(12.16,9,4.25));bpy.data.objects.remove(wall,do_unlink=True)
skirt=bpy.data.objects['Skirting rail.001'];box(skirt,'East inset skirting',(11.391,0,0),(11.409,4.6,.1));box(skirt,'East return skirting',(11.4,4.591,0),(12,4.609,.1));box(skirt,'East warehouse skirting',(11.991,4.6,0),(12.009,9,.1));bpy.data.objects.remove(skirt,do_unlink=True)
for name,zlo,zhi in [('Floor slab',-.16,0),('Ceiling',4.25,4.37)]:
 o=bpy.data.objects[name];box(o,name+' front footprint',(0,0,zlo),(11.4,4.6,zhi));box(o,name+' rear footprint',(0,4.6,zlo),(12,9,zhi));bpy.data.objects.remove(o,do_unlink=True)
# Trim only the beams and decorative floor joints in the moved wall strip.
for name in ['Roof beam','Roof beam.001','Concrete saw joint.005','Concrete saw joint.006']:
 o=bpy.data.objects[name];o.location.x=5.7;o.dimensions.x=11.4
joint=bpy.data.objects['Concrete saw joint.004'];joint.location.y=6.8;joint.dimensions.y=4.4
s['hb_factory_east_L_wall']=True;s['hb_room_footprint_xy']=json.dumps([[0,0],[11.4,0],[11.4,4.6],[12,4.6],[12,9],[0,9]])
bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(p))
O=R/'artifacts/factory_layout_revision';O.mkdir(exist_ok=True);(O/'wall_move.json').write_text(json.dumps({'wall_inset_m':.6,'transition_y_m':4.6,'unchanged':['warehouse partition','warehouse door','rear outer wall'],'footprint_xy':json.loads(s['hb_room_footprint_xy'])},indent=2))
