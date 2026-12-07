import bpy,json,shutil,math
from pathlib import Path
from mathutils import Vector
R=Path(__file__).resolve().parents[2];p=R/'source/blender_master/retail.blend';b=R/'source/history/r10_clear_grasp/retail.blend';b.parent.mkdir(parents=True,exist_ok=True)
if not b.exists():shutil.copy2(p,b)
bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
if s.get('hb_r10_clear_grasp'):raise SystemExit('Already authored')
o=next(o for o in s.objects if o.get('task_instance')=='R07');ma=next(c.active_material for c in o.children if c.name.startswith('Basket top grip'))
for c in list(o.children):
 if c.name.startswith(('Basket top grip','Handle pivot','Hinged handle arm')):bpy.data.objects.remove(c,do_unlink=True)
h=bpy.data.objects.new('R07_folding_handle',None);s.collection.objects.link(h);h.parent=o;h.location=(0,0,.18)
for k,v in dict(sim_body=True,task_instance='R07_folding_handle',hb_body_id='R07_folding_handle',sim_joint='hinge',axis=[1,0,0],range=[-100,0],mass=.06,damping=.15,frictionloss=.2,grasp=[0,0,.21],asset_id='folding_basket_handle').items():h[k]=v
def bar(parent,name,a,b,r):
 a,b=Vector(a),Vector(b);bpy.ops.mesh.primitive_cylinder_add(vertices=24,radius=r,depth=(b-a).length);c=bpy.context.object;c.name=name;c.parent=parent;c.location=(a+b)/2;c.rotation_mode='QUATERNION';c.rotation_quaternion=(b-a).to_track_quat('Z','Y');c.data.materials.append(ma);c['hb_collision_type']='cylinder'
 for poly in c.data.polygons:poly.use_smooth=True
for x in [-.267,.267]:
 bar(h,'Foldable basket arm',(x,0,0),(x,0,.21),.009)
 bar(o,'Basket hinge axle',(math.copysign(.24,x),0,.18),(x,0,.18),.014)
bar(h,'Foldable basket top grip',(-.267,0,.21),(.267,0,.21),.012)
o['grasp']=[0,0,.39]
res=json.loads(s.get('hb_task40_resets','{}'))
for name,x,y,yaw in [('R20',3.755,1.53,math.pi/2),('R23',3.975,1.53,math.pi/2),('R21',3.875,1.69,0)]:
 old=res['R10'][name];old['position'][:2]=[x,y];old['quaternion']=[math.cos(yaw/2),0,0,math.sin(yaw/2)]
s['hb_task40_resets']=json.dumps(res);j=json.loads(s.get('hb_task40_joint_resets','{}'));j.setdefault('R10',{})['R07_folding_handle_joint']=math.radians(-100);s['hb_task40_joint_resets']=json.dumps(j);s['hb_r10_clear_grasp']=True;bpy.ops.wm.save_as_mainfile(filepath=str(p))
