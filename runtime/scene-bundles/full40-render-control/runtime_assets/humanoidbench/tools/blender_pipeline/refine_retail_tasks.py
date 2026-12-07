"""Author nearer retail task stations and common shallow shopping baskets."""
import bpy,json,math
from pathlib import Path
from mathutils import Vector,Matrix
R=Path(__file__).resolve().parents[2];p=R/'source/blender_master/retail.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
if s.get('hb_retail_near_stations_v1'):raise SystemExit('Already authored')
O={o.get('task_instance'):o for o in s.objects if o.get('sim_body')};bpy.context.view_layer.update()
# Move R04 stock to the nearer island's west/front end; reserve R05's east-side bay.
O['R20'].location=(2.78,3.55,.719996);O['R20'].rotation_mode='QUATERNION';O['R20'].rotation_quaternion=(math.sqrt(.5),0,0,math.sqrt(.5))
removed=[]
for n,o in list(O.items()):
 if not n.startswith('SHOP_STOCK_'):continue
 x,y,z=o.matrix_world.translation
 if (.68<z<.78 and ((abs(x-2.78)<.15 and abs(y-3.55)<.21) or (6.7<x<7.02 and 3.3<y<3.96))):
  removed.append(n)
  for c in list(o.children_recursive):bpy.data.objects.remove(c,do_unlink=True)
  bpy.data.objects.remove(o,do_unlink=True)
O['R13'].location=(3.8,6.55,.7499995);O['R14'].location=(3.8,6.55,0)
# 15 cm rim height, 12 cm handle rise; keep base plate and mass/friction unchanged.
def bar(parent,name,a,b,r,mat):
 a,b=Vector(a),Vector(b);bpy.ops.mesh.primitive_cylinder_add(vertices=24,radius=r,depth=(b-a).length);c=bpy.context.object;c.name=name;c.parent=parent;c.location=(a+b)/2;c.rotation_mode='QUATERNION';c.rotation_quaternion=(b-a).to_track_quat('Z','Y');c.data.materials.append(mat);c['hb_collision_type']='cylinder'
for n in ['R07','R08','R13']:
 o=O[n];h=O[n+'_folding_handle'];bpy.context.view_layer.update();parts=[c for c in o.children if c.type=='MESH' and not c.name.startswith('Basket hinge axle')];top=max((c.matrix_local@Vector(v)).z for c in parts for v in c.bound_box);factor=(.15-.018)/(top-.018)
 for c in parts:
  T=c.matrix_local.copy();c.data=c.data.copy()
  for v in c.data.vertices:
   v.co=T@v.co
   if v.co.z>.018:v.co.z=.018+(v.co.z-.018)*factor
  c.matrix_local=Matrix.Identity(4)
 for c in list(o.children):
  if c.name.startswith('Basket hinge axle'):bpy.data.objects.remove(c,do_unlink=True)
 mat=h.children[0].active_material
 for c in list(h.children):bpy.data.objects.remove(c,do_unlink=True)
 h.location=(0,0,.15);h['grasp']=(0,0,.12)
 for x in [-.267,.267]:
  bar(h,'Foldable basket arm',(x,0,0),(x,0,.12),.009,mat);bar(o,'Basket hinge axle',(math.copysign(.24,x),0,.15),(x,0,.15),.014,mat)
 bar(h,'Foldable basket top grip',(-.267,0,.12),(.267,0,.12),.011,mat)
 o['grasp']=(0,0,.27);o['hb_handle_upright_height_m']=.27;o['hb_basket_rim_height_m']=.15
res=json.loads(s.get('hb_task40_resets','{}'));res['R10'].pop('R21',None)
for t,poses in res.items():
 for n in removed:poses.pop(n,None)
 if t!='R10':poses.pop('R20',None)
s['hb_task40_resets']=json.dumps(res)
sp=json.loads(s['hb_task40_robot_spawns']);sp['R04']={'xy':[2.12,3.55],'yaw':0,'operation_side':'near checkout, facing west side of S10 island'};s['hb_task40_robot_spawns']=json.dumps(sp)
go=json.loads(s.get('hb_task40_goals','{}'));go['R05']={'placement':{'R05':{'local_min':[-1.1,-.43,.72],'local_max':[-.6,-.18,1.10]}}};s['hb_task40_goals']=json.dumps(go)
s['hb_retail_near_stations_v1']=True;bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(p));print('Removed stock for task bays',removed)
