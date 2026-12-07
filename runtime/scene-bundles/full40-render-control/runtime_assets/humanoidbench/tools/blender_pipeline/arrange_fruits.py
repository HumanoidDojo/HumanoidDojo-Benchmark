import bpy,math,json
from pathlib import Path
R=Path(__file__).resolve().parents[2]
for sc in ['reference_apartment']:
 p=R/'source/blender_master'/f'{sc}.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene;O={o.get('task_instance',o.name):o for o in s.objects if o.get('sim_body')}
 for n,y in [('orange',2.91),('lemon',3.04),('pear',3.18),('apple',3.31),('banana',3.48)]:
  o=O['H_fruit' if n=='apple' else 'H_fruit_'+n];o.location.x=7.90 if sc=='reference_apartment' else 9.97;o.location.y=y if sc=='reference_apartment' else y+6.44
  if n in ['lemon','banana']:o.rotation_quaternion=(math.sqrt(.5),0,0,math.sqrt(.5))
 res=json.loads(s.get('hb_task40_resets','{}'))
 for r in res.values():
  if 'H_fruit' in r:r['H_fruit']['position']=list(O['H_fruit'].location)
 s['hb_task40_resets']=json.dumps(res);bpy.ops.wm.save_as_mainfile(filepath=str(p))
