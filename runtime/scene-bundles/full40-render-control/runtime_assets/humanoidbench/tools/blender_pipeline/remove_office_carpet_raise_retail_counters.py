"""Author carpet removal and 15 cm taller retail counters in Blender masters."""
import bpy,json
from pathlib import Path
from mathutils import Vector
R=Path(__file__).resolve().parents[2]
report={}
bpy.context.preferences.filepaths.save_version=0
for key in ('office','retail'):
 path=R/'source/blender_master'/f'{key}.blend'
 bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False,use_scripts=False)
 s=bpy.context.scene
 marker='hb_office_no_carpet_retail_counter_plus15cm'
 if s.get(marker):
  print(key,'already authored');continue
 bpy.context.view_layer.update()
 if key=='office':
  carpet=[o for o in s.objects if o.name.startswith('Carpet tile')]
  assert len(carpet)==192,len(carpet)
  assert bpy.data.objects.get('Floor slab') is not None
  for o in carpet:bpy.data.objects.remove(o,do_unlink=True)
  report[key]={'removed_carpet_tiles':len(carpet),'floor_slab_retained':True}
 else:
  bodies={o.get('task_instance'):o for o in s.objects if o.get('sim_body')}
  counters={}
  for name in ('R01','R02','Checkout return'):
   body=bodies[name]
   top=next(c for c in body.children_recursive if c.name.startswith('Stone worktop'))
   before=max((top.matrix_world@Vector(v)).z for v in top.bound_box)
   for ob in body.children_recursive:
    if ob.type!='MESH':continue
    if ob.name.startswith('Recessed toe kick'):continue
    matrix=ob.matrix_world.copy();inverse=matrix.inverted()
    points=[matrix@v.co for v in ob.data.vertices]
    lo=min(v.z for v in points);hi=max(v.z for v in points)
    ob.data=ob.data.copy()
    for vertex,point in zip(ob.data.vertices,points):
     # Extend the cabinet down to its original footprint. Drawer faces,
     # handles, slab and POS devices translate without changing proportions.
     point.z+=.15*(point.z-lo)/(hi-lo) if ob.name.startswith('Counter carcass') else .15
     vertex.co=inverse@point
    ob.data.update()
   counters[name]={'old_worktop_m':before,'new_worktop_m':before+.15}
  moved=['R08','R09','R10']
  for name in moved:bodies[name].location.z+=.15
  resets=json.loads(s.get('hb_task40_resets','{}'))
  for poses in resets.values():
   for name in moved:
    if name in poses:poses[name]['position'][2]+=.15
  s['hb_task40_resets']=json.dumps(resets)
  report[key]={'counters':counters,'raised_props':moved,'delta_m':.15}
 s[marker]=True
 bpy.context.view_layer.update()
 bpy.ops.wm.save_as_mainfile(filepath=str(path))
out=R/'artifacts/counter_floor_revision';out.mkdir(exist_ok=True)
if report:(out/'authoring.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
