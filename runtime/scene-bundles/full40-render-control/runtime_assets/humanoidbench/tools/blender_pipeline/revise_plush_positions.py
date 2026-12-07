import bpy,json
from pathlib import Path
from mathutils import Vector
R=Path(__file__).resolve().parents[2]
for sc in ['reference_apartment','office']:
 p=R/'source/blender_master'/f'{sc}.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
 if sc=='reference_apartment' and not s.get('hb_plush_forward_upright_v1'):
  dog=next(o for o in s.objects if o.get('task_instance')=='H_doll_floor');dog.location.x-=.04
  bear=next(o for o in s.objects if o.get('task_instance')=='H_doll_bed')
  meshes=[o for o in bear.children_recursive if o.type=='MESH' and not o.get('hb_no_collision')]
  bpy.context.view_layer.update();old_bottom=min((o.matrix_world@Vector(v)).z for o in meshes for v in o.bound_box)
  bear.rotation_mode='QUATERNION';bear.rotation_quaternion=(1,0,0,0);bpy.context.view_layer.update()
  new_bottom=min((o.matrix_world@Vector(v)).z for o in meshes for v in o.bound_box);bear.location.z+=old_bottom-new_bottom
  s['hb_plush_forward_upright_v1']=True
  print('dog forward 4cm',list(dog.location),'bear bottom',old_bottom,'bear pos',list(bear.location),flush=True)
 if sc=='office':
  removed=[]
  for o in list(s.objects):
   if any(k in o.name.lower() for k in ['carpet','woven rug']):removed.append(o.name);bpy.data.objects.remove(o,do_unlink=True)
  s['hb_no_office_floor_rugs']=True;print('office rugs removed',removed,flush=True)
 bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(p))
p=R/'tasks/catalog40.json';data=json.loads(p.read_text())
for t in data['tasks']:
 if t['id']=='H04':
  t['instruction']='抓起床上直立的小熊玩偶，放到旁边桌上';t['stages'][0]='抓取床上直立的小熊玩偶';t['constraints']=['初始小熊直立放置，放到桌上后姿态不限']
p.write_text(json.dumps(data,ensure_ascii=False,indent=2))
