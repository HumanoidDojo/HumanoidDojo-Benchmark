"""Blender-authoritative pallet storage, sparse second shelf and cart destinations."""
import bpy,json,shutil,math
from pathlib import Path
from mathutils import Vector
R=Path(__file__).resolve().parents[2];p=R/'source/blender_master/factory.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
if s.get('hb_factory_routes_v2'):raise SystemExit('already revised')
b=R/'source/history/factory_routes_v2/factory.blend';b.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,b)
O={o.get('task_instance'):o for o in s.objects if o.get('sim_body')};removed=set()
def delete(o):
 removed.add(o['task_instance'])
 for c in list(o.children_recursive):bpy.data.objects.remove(c,do_unlink=True)
 bpy.data.objects.remove(o,do_unlink=True)
def clone(src,name,pos):
 bpy.context.view_layer.update()
 mapping={}
 for old in [src,*src.children_recursive]:
  new=old.copy();s.collection.objects.link(new);mapping[old]=new
  if old.data:new.data=old.data.copy()
 for old,new in mapping.items():
  if old!=src:new.parent=mapping.get(old.parent);new.matrix_local=old.matrix_local.copy()
 root=mapping[src];root.name=name;root['task_instance']=name;root['hb_body_id']=name;root.location=pos
 return root
def upright(o,pos,yaw=0):
 o.location=pos;o.rotation_mode='QUATERNION';o.rotation_quaternion=(math.cos(yaw/2),0,0,math.sin(yaw/2))
# Exactly two centered, front-row cartons on the second shelf of each rack.
for name,o in list(O.items()):
 if name and name.startswith('STOCK_'):delete(o)
upright(O['F09'],(2.05,7.93,.749996));upright(O['F10'],(8.68,7.40,.749996),-math.pi/2)
for name,pos,yaw in [('STOCK_F02_1_center',(2.55,7.93,.749996),0),('STOCK_F04_1_center',(8.68,6.90,.749996),-math.pi/2),('STOCK_S23_1_center_a',(10.55,8.08,.749996),0),('STOCK_S23_1_center_b',(11.05,8.08,.749996),0)]:
 o=clone(O['F09'],name,pos);upright(o,pos,yaw)
# Raise existing pallet deck by 12 cm with physical wooden supports below it.
pallet=O['S20'];pallet.location.z+=.12
mat=next(c.data.materials[0] for c in pallet.children_recursive if c.type=='MESH' and c.data.materials)
for x in [-.45,0,.45]:
 bpy.ops.mesh.primitive_cube_add(size=1);o=bpy.context.object;o.name='Raised pallet wooden support';o.parent=pallet;o.location=(x,0,.06-pallet.location.z);o.scale=(.12,.70,.12);o.data.materials.append(mat)
for n in ['F08','F11','S21_0.6','S21_1.15']:O[n].location.z+=.12
for n in ['S21_0.6','S21_1.15']:
 pos=O[n].location.copy();pos.z+=.26;clone(O['F09'],'PALLET_upper_'+n.replace('.','_'),pos)
# Two additional stacks, using the same medium-size, handleless carton.
for idx,(x,y) in enumerate([(.9,3.4),(2.5,5.4)]):
 clone(pallet,f'PALLET_extra_{idx}',(x,y,pallet.location.z))
 for level in range(2):
  for col in range(2):
   for row in range(2):
    pos=(x+(-.26 if col==0 else .26),y+(-.20 if row==0 else .20),.343996+.26*level)
    o=clone(O['F09'],f'PALLET_box_{idx}_{level}_{col}_{row}',pos);upright(o,pos)
upright(O['F06'],(5.4,4.8,float(O['F06'].location.z)),-math.pi/2)
upright(O['F05'],(4.9,2.05,float(O['F05'].location.z)))
res=json.loads(s.get('hb_task40_resets','{}'))
for tid,poses in res.items():
 for n in removed|{'F05','F06','F09'}:poses.pop(n,None)
 if 'F11' in poses:poses['F11']['position'][2]+=.12
s['hb_task40_resets']=json.dumps(res)
layouts=json.loads(s.get('hb_layout_overrides','{}'))
for e in layouts.values():
 for n in removed|{'F05','F06','F09','F08','F11'}:e.get('poses',{}).pop(n,None)
 e['deleted']=[n for n in e.get('deleted',[]) if n not in removed]
s['hb_layout_overrides']=json.dumps(layouts)
sp=json.loads(s['hb_task40_robot_spawns']);sp['I04']['xy']=[2.05,7.30];sp['I08']={'xy':[5.4,3.65],'yaw':math.pi/2,'operation_side':'behind handle, facing conveyor'};s['hb_task40_robot_spawns']=json.dumps(sp)
s['hb_task40_goals']=json.dumps({'I05':{'placement':{'F04':{'local_min':[.8,-.40,.75],'local_max':[1.45,.15,1.30]}}},'I07':{'placement':{'F02':{'local_min':[-1.5,-.40,.75],'local_max':[-.8,.20,1.30]}}},'I08':{'push':{'F06':{'position_xy':[5.4,5.60],'destination':'F03'}}},'I09':{'push':{'F05':{'position_xy':[3.65,2.05],'destination':'F01'}}}})
ex=json.loads(s.get('hb_contact_exclusions','[]'));s['hb_contact_exclusions']=json.dumps([p for p in ex if not removed.intersection(p)])
s['hb_factory_routes_v2']=json.dumps({'second_shelf_only':True,'boxes_per_rack':2,'pallet_deck_height_m':.344,'extra_pallets':2,'cart_goals':'hb_task40_goals'})
for o in s.objects:
 if str(o.get('task_instance','')).startswith(('PALLET_box_0_1','PALLET_box_1_1','PALLET_upper_')):o.location.x+=.012;o.location.y+=.012
s['hb_staggered_pallet_tops']=True
bpy.ops.wm.save_as_mainfile(filepath=str(p))
