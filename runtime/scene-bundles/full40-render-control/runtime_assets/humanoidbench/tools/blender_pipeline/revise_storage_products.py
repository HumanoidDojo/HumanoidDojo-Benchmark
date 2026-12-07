"""Author storage layout, reference cereal cartons and audited contact properties in Blender."""
import bpy,json,math,shutil
from pathlib import Path
from mathutils import Vector,Matrix
R=Path(__file__).resolve().parents[2]
MARK='hb_storage_products_v3'
def clone(src,name,pos):
 bpy.context.view_layer.update();mp={}
 for old in [src,*src.children_recursive]:
  new=old.copy();s.collection.objects.link(new);mp[old]=new
  if old.data:new.data=old.data.copy()
 for old,new in mp.items():
  if old!=src:new.parent=mp.get(old.parent);new.matrix_local=old.matrix_local.copy()
 o=mp[src];o.name=name;o['task_instance']=name;o['hb_body_id']=name;o.location=pos;return o
def delete(o):
 removed.add(o.get('task_instance',''))
 for c in list(o.children_recursive):bpy.data.objects.remove(c,do_unlink=True)
 bpy.data.objects.remove(o,do_unlink=True)
def bar(parent,name,a,b,r,mat):
 a,b=Vector(a),Vector(b);bpy.ops.mesh.primitive_cylinder_add(vertices=24,radius=r,depth=(b-a).length);c=bpy.context.object;c.name=name;c.parent=parent;c.location=(a+b)/2;c.rotation_mode='QUATERNION';c.rotation_quaternion=(b-a).to_track_quat('Z','Y');c.data.materials.append(mat);c['hb_collision_type']='cylinder'
def carton_mesh(parent,mat):
 # Separate face vertices retain per-face UV mapping onto the supplied photograph.
 w,d,h=.14,.045,.22
 faces=[([(-w/2,-d/2,0),(w/2,-d/2,0),(w/2,-d/2,h),(-w/2,-d/2,h)],[(780,1020),(1281,861),(1322,91),(760,168)]),
 ([(w/2,d/2,0),(-w/2,d/2,0),(-w/2,d/2,h),(w/2,d/2,h)],[(780,1020),(1281,861),(1322,91),(760,168)]),
 ([(-w/2,d/2,0),(-w/2,-d/2,0),(-w/2,-d/2,h),(-w/2,d/2,h)],[(633,897),(767,1015),(748,167),(591,118)]),
 ([(w/2,-d/2,0),(w/2,d/2,0),(w/2,d/2,h),(w/2,-d/2,h)],[(633,897),(767,1015),(748,167),(591,118)]),
 ([(-w/2,-d/2,h),(w/2,-d/2,h),(w/2,d/2,h),(-w/2,d/2,h)],[(765,155),(1313,88),(1120,49),(597,109)]),
 ([(-w/2,d/2,0),(w/2,d/2,0),(w/2,-d/2,0),(-w/2,-d/2,0)],[(900,100),(1000,100),(1000,110),(900,110)])]
 mesh=bpy.data.meshes.new('Thin printed paperboard');mesh.from_pydata([v for vs,uv in faces for v in vs],[],[tuple(range(i*4,i*4+4)) for i in range(6)]);mesh.materials.append(mat);uv=mesh.uv_layers.new()
 for poly,(_,coords) in zip(mesh.polygons,faces):
  for li,(x,y) in zip(poly.loop_indices,coords):uv.data[li].uv=(x/1920,1-y/1080)
 ob=bpy.data.objects.new('Cereal paperboard box',mesh);s.collection.objects.link(ob);ob.parent=parent
 bevel=ob.modifiers.new('Folded paperboard edges','BEVEL');bevel.width=.00065;bevel.segments=2
 parent['mass']=.35;parent['grasp']=(0,0,.11);parent['package_dimensions_m']=(w,d,h)
 # Fold seam is visual only, so no extra collision protrusion.
 bpy.ops.mesh.primitive_cube_add(size=1);c=bpy.context.object;c.name='Paperboard folding seam';c.parent=parent;c.location=(0,0,h+.0001);c.scale=(w-.003,.0007,.0003);c.data.materials.append(mat);c['hb_no_collision']=True

records={}
for key in ['factory','retail','office','reference_apartment']:
 p=R/'source/blender_master'/f'{key}.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
 if s.get(MARK):continue
 backup=R/'source/history/storage_products_v3'/p.name;backup.parent.mkdir(parents=True,exist_ok=True)
 if not backup.exists():shutil.copy2(p,backup)
 O={o.get('task_instance'):o for o in s.objects if o.get('sim_body')};removed=set();bpy.context.view_layer.update()
 if key=='factory':
  for n,o in list(O.items()):
   if n.startswith(('PALLET_extra_','PALLET_box_','STOCK_','PALLET_upper_')):delete(o)
  pallet=O['S20'];pallet.location.z-=.06
  for c in pallet.children:
   if c.name.startswith('Raised pallet wooden support'):c.location.z=.03-pallet.location.z;c.scale.z=.06
  for n in ['F08','F11','S21_0.6','S21_1.15']:O[n].location.z-=.06
  # Put task cartons on the upper layer, avoiding boxed-in lower-layer grasps.
  for n in ['F08','F11']:
   o=O[n];clone(O['F09'],'PALLET_bottom_'+n,tuple(o.location));o.location.z+=.26;o.location.x+=.012;o.location.y+=.012
  for n in ['S21_0.6','S21_1.15']:
   pos=O[n].location.copy();pos.z+=.26;pos.x+=.012;pos.y+=.012;clone(O['F09'],'PALLET_upper_'+n.replace('.','_'),pos)
  # Racks: four shelf levels, two depth rows. Only F02's second shelf is sparse.
  for rack in ['F02','F04','S23']:
   r=O[rack];rot=r.matrix_world.to_quaternion();center=r.matrix_world.translation
   xs=[-1.25,-.75,-.25,.25,.75,1.25] if rack!='S23' else [-.72,-.24,.24,.72]
   for lev,z in enumerate([.15,.75,1.35,1.95]):
    slots=[(-.25,-.27),(.25,-.27)] if rack=='F02' and lev==1 else [(x,y) for x in xs for y in [-.19,.19]]
    for i,(x,y) in enumerate(slots):
     pos=center+rot@Vector((x,y,z-.000004))
     n='F09' if rack=='F02' and lev==1 and i==0 else 'F10' if rack=='F04' and lev==1 and i==4 else f'STOCK_{rack}_{lev}_{i}'
     o=O[n] if n in ['F09','F10'] else clone(O['F09'],n,pos)
     o.location=pos;o.rotation_mode='QUATERNION';o.rotation_quaternion=rot
  res=json.loads(s.get('hb_task40_resets','{}'))
  for poses in res.values():
   for n in removed:poses.pop(n,None)
   if 'F11' in poses:poses['F11']['position']=list(O['F11'].location)
  s['hb_task40_resets']=json.dumps(res)
  lay=json.loads(s.get('hb_layout_overrides','{}'))
  for e in lay.values():
   for n in removed:e.get('poses',{}).pop(n,None)
   e['deleted']=[n for n in e.get('deleted',[]) if n not in removed]
  # I05's carried carton reserves a destination slot only in that task reset.
  lay.setdefault('I05',{})['deleted']=['STOCK_F04_1_10','STOCK_F04_1_11']
  s['hb_layout_overrides']=json.dumps(lay)
  goals=json.loads(s.get('hb_task40_goals','{}'));goals['I05']['placement']['F04']={'local_min':[1.03,-.36,.75],'local_max':[1.47,.36,1.15]};s['hb_task40_goals']=json.dumps(goals)
 if key=='retail':
  mat=bpy.data.materials.new('Cereal_reference_print');mat.use_nodes=True;bs=mat.node_tree.nodes.get('Principled BSDF');bs.inputs['Roughness'].default_value=.68
  im=bpy.data.images.load(str(R/'source/references/cereal_carton.png'),check_existing=True);im.pack();tex=mat.node_tree.nodes.new('ShaderNodeTexImage');tex.image=im;mat.node_tree.links.new(tex.outputs['Color'],bs.inputs['Base Color'])
  for o in list(O.values()):
   if o.get('asset_id')=='product_box':
    for c in list(o.children_recursive):bpy.data.objects.remove(c,do_unlink=True)
    carton_mesh(o,mat)
  # Same 18cm pivot and 21cm handle rise on every shopping basket.
  for o in [o for o in O.values() if o.get('asset_id')=='shopping_basket']:
   n=o['task_instance'];bpy.context.view_layer.update();mat2=next(c.active_material for c in o.children if c.type=='MESH' and c.active_material)
   for c in list(o.children):
    if c.name.startswith(('Basket top grip','Handle pivot','Hinged handle arm','Basket hinge axle')) or c.get('asset_id')=='folding_basket_handle':
     for cc in list(c.children_recursive):bpy.data.objects.remove(cc,do_unlink=True)
     bpy.data.objects.remove(c,do_unlink=True)
   # Body roots may have a historical nonuniform scale: bake it before adding common hardware.
   scale=o.scale.copy()
   for c in o.children:c.matrix_local=Matrix.Diagonal(Vector((*scale,1)))@c.matrix_local
   o.scale=(1,1,1)
   h=bpy.data.objects.new(n+'_folding_handle',None);s.collection.objects.link(h);h.parent=o;h.location=(0,0,.18)
   for k,v in dict(sim_body=True,task_instance=h.name,hb_body_id=h.name,sim_joint='hinge',axis=[1,0,0],range=[-100,0],mass=.06,damping=.15,frictionloss=.2,grasp=[0,0,.21],asset_id='folding_basket_handle').items():h[k]=v
   for x in [-.267,.267]:
    bar(h,'Foldable basket arm',(x,0,0),(x,0,.21),.009,mat2);bar(o,'Basket hinge axle',(math.copysign(.24,x),0,.18),(x,0,.18),.014,mat2)
   bar(h,'Foldable basket top grip',(-.267,0,.21),(.267,0,.21),.012,mat2);o['grasp']=(0,0,.39);o['hb_handle_upright_height_m']=.39
  jr=json.loads(s.get('hb_task40_joint_resets','{}'));jr['R04']={n+'_folding_handle_joint':-math.pi/2 for n in ['R07','R08','R13']};s['hb_task40_joint_resets']=json.dumps(jr)
 if key=='office':
  o=O['O09'];bpy.context.view_layer.update();origin=o.matrix_world.translation.copy();A=Matrix.Diagonal(Vector((.85,.75,1,1)))
  for c in o.children_recursive:
   if c.type=='MESH':
    M=c.matrix_world.copy();T=M.inverted()@Matrix.Translation(origin)@A@Matrix.Translation(-origin)@M;c.data=c.data.copy();c.data.transform(T)
  o['hb_cushion_resize']=[.85,.75,1]
 # Audit all collision owners, including imported seed geometry.
 rows=[]
 for o in s.objects:
  if not o.get('sim_body'):continue
  n=o.get('task_instance',o.name);wheel=('wheel' in n.lower() or 'castor' in n.lower());old=list(o.get('hb_friction',(.8,.015,.002)));fr=[max(old[0],1.1),old[1] if wheel else max(old[1],.01),old[2] if wheel else max(old[2],.0005)];o['hb_friction']=fr
  seed=json.loads(o['hb_seed']) if o.get('hb_seed') else None
  if seed:
   for c in seed['collisions']:
    f=c.get('friction',old);c['friction']=[max(float(f[0]),1.1),f[1] if wheel else max(float(f[1]),.01),f[2] if wheel else max(float(f[2]),.0005)]
   o['hb_seed']=json.dumps(seed)
  moving=bool(o.get('sim_joint') or (seed and seed.get('joints')));mass=float(seed['mass'] if seed else o.get('mass',0))
  if moving:assert mass>0,(key,n,'missing dynamic mass')
  rows.append({'id':n,'moving':moving,'mass_kg':mass if moving else None,'fixed_support':not moving,'friction':fr,'rolling_joint_preserved':wheel})
 s[MARK]=True;bpy.ops.wm.save_as_mainfile(filepath=str(p));records[key]=rows
out=R/'artifacts/storage_products_revision';out.mkdir(parents=True,exist_ok=True);(out/'source_physics_audit.json').write_text(json.dumps(records,indent=2))
