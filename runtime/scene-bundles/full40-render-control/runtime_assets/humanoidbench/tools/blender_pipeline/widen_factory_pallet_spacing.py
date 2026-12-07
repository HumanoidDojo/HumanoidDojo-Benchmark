"""Widen the existing pallet's carton spacing, retaining two supported layers."""
import bpy,json
from pathlib import Path
from mathutils import Vector
R=Path(__file__).resolve().parents[2];p=R/'source/blender_master/factory.blend'
bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
if s.get('hb_pallet_spacing_25cm'):raise SystemExit('Already authored')
O={o.get('task_instance'):o for o in s.objects if o.get('sim_body')}
rows={'PALLET_bottom_F08':(.575,5.125),'PALLET_bottom_F11':(1.225,5.125),
      'S21_0.6':(.575,5.675),'S21_1.15':(1.225,5.675),
      'F08':(.587,5.137),'F11':(1.237,5.137),
      'PALLET_upper_S21_0_6':(.587,5.687),'PALLET_upper_S21_1_15':(1.237,5.687)}
report={}
for name,xy in rows.items():
 o=O[name];before=list(o.location);o.location.x,o.location.y=xy
 report[name]={'before':before,'after':list(o.location)}
# Widen only the pallet depth so the spaced rear cartons remain fully supported.
pallet=O['S20'];cy=pallet.matrix_world.translation.y
for c in pallet.children_recursive:
 if c.type!='MESH':continue
 c.data=c.data.copy();m=c.matrix_world.copy();inv=m.inverted()
 for v in c.data.vertices:
  point=m@v.co;point.y=cy+(point.y-cy)*(.96/.805);v.co=inv@point
 c.data.update()
res=json.loads(s.get('hb_task40_resets','{}'))
for poses in res.values():
 for name,xy in rows.items():
  if name in poses:poses[name]['position'][:2]=list(xy)
s['hb_task40_resets']=json.dumps(res)
s['hb_pallet_spacing_25cm']=True
bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(p))
out=R/'artifacts/factory_task_physics';out.mkdir(exist_ok=True)
(out/'pallet_authoring.json').write_text(json.dumps({'boxes':report,'nominal_horizontal_clearance_m':.25,'pallet_depth_m':.96},indent=2))
