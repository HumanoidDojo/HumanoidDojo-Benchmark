"""Blender-authoritative corrections requested after revision29 review."""
import bpy,json,math
from pathlib import Path
R=Path(__file__).resolve().parents[2]
for key in ['office','factory','reference_apartment']:
 p=R/'source/blender_master'/f'{key}.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
 if s.get('hb_followup29'):continue
 O={o.get('task_instance',o.name):o for o in s.objects if o.get('sim_body')};res=json.loads(s.get('hb_task40_resets','{}'))
 def remove(o):
  for c in list(o.children_recursive):bpy.data.objects.remove(c,do_unlink=True)
  bpy.data.objects.remove(o,do_unlink=True)
 if key=='office':
  # One basket only. O01 keeps it on the three-drawer pedestal, like O05.
  res.get('O01',{}).pop('O08',None)
  remove(O['O12'])
  for r in res.values():r.pop('O12',None)
  o=O['O14'];o.rotation_mode='QUATERNION';o.rotation_quaternion=(math.sqrt(.5),0,0,math.sqrt(.5))
  for r in res.values():
   if 'O14' in r:r['O14']['quaternion']=list(o.rotation_quaternion)
 elif key=='factory':
  for n in ['S20','S21_0.6','S21_1.15','F08','F11']:O[n].location.z-=.12
  for c in O['S20'].children:
   if c.name.startswith('Pallet riser block'):c.location.z=-.05;c.scale.z*=.10/.22
  for r in res.values():
   for n in ['F08','F11']:
    if n in r:r[n]['position'][2]-=.12
 else:
  remove(O['H_fruit_shelf'])
  # Existing fridge shelf tops: 0.605 and 1.1775879 m, measured from source collisions.
  O['H_fruit'].location=(7.90,3.35,.60505) if key=='reference_apartment' else (9.92,9.78,1.177638)
  O['H_fruit'].rotation_mode='QUATERNION';O['H_fruit'].rotation_quaternion=(1,0,0,0)
  for r in res.values():
   if 'H_fruit' in r:r['H_fruit']={'position':list(O['H_fruit'].location),'quaternion':[1,0,0,0]}
  for c in O['H_trash_pedal'].children:
   if c.name.startswith('Wide nonslip foot pedal'):c.location.y=-.18;c.scale.y*=.5
   if c.name.startswith('Pedal traction rib'):c.location.y=-.18;c.scale.y*=.06/.11
 s['hb_task40_resets']=json.dumps(res);s['hb_followup29']=True;bpy.ops.wm.save_as_mainfile(filepath=str(p))
