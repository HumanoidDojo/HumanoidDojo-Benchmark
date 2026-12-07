"""Fix audited furniture/wall and floor intersections in authored masters."""
import bpy,json
from pathlib import Path
R=Path(__file__).resolve().parents[2];changes={}
for scene in ['office','retail']:
 p=R/'source/blender_master'/f'{scene}.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
 if s.get('hb_global_contact_clearance_v1'):continue
 moved={}
 if scene=='office':
  rugs=[o for o in s.objects if 'rug' in o.name.lower() or 'carpet' in o.name.lower()]
  for o in rugs:bpy.data.objects.remove(o,do_unlink=True)
  for o in s.objects:
   if o.get('sim_body') and not (o.parent and o.parent.get('sim_body')) and o.location.y>5.3 and o.location.x<3.6:
    o.location.y-=.012;moved[o['task_instance']]=[0,-.012,0]
  changes[scene]={'removed_remaining_rugs':len(rugs),'shifted_cabinets_and_contents_m':.012}
 else:
  tiles=[o for o in s.objects if o.name.startswith('Porcelain floor tile')]
  for o in tiles:o.location.z-=.008
  O={o.get('task_instance'):o for o in s.objects if o.get('sim_body')}
  O['Checkout return'].location.y+=.14;moved['Checkout return']=[0,.14,0]
  O['R07'].location.z-=.008;moved['R07']=[0,0,-.008]
  changes[scene]={'floor_tiles_top_z_m':0,'checkout_side_clearance_shift_m':.14,'floor_basket_lowered_m':.008}
 res=json.loads(s.get('hb_task40_resets','{}'))
 for poses in res.values():
  for name,delta in moved.items():
   if name in poses:poses[name]['position']=[a+b for a,b in zip(poses[name]['position'],delta)]
 if scene=='retail':
  for name in ['R20','R23']:res['R10'][name]['position'][2]-=.008
 s['hb_task40_resets']=json.dumps(res);s['hb_global_contact_clearance_v1']=True
 bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(p))
(R/'artifacts/operation_region_audit/blender_fixes.json').write_text(json.dumps(changes,indent=2))
