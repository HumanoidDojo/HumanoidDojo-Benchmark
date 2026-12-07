"""2026-10-29 user revision, authored only in saved Blender masters."""
import bpy,json,math,sys
from pathlib import Path
from mathutils import Vector,Matrix
R=Path(__file__).resolve().parents[2];key=sys.argv[1];p=R/'source/blender_master'/f'{key}.blend'
bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
if s.get('hb_revision_20261029'):raise SystemExit('Already authored')
O={o.get('task_instance',o.name):o for o in s.objects if o.get('sim_body')};res=json.loads(s.get('hb_task40_resets','{}'));sp=json.loads(s.get('hb_task40_robot_spawns','{}'))
def owner(o):
 while o and not o.get('sim_body'):o=o.parent
 return o
def own(o):return [c for c in o.children_recursive if owner(c)==o and c.type in ['MESH','FONT']]
def clear(o):
 for c in own(o):bpy.data.objects.remove(c,do_unlink=True)
 if 'hb_seed' in o:del o['hb_seed']
def delete(o):
 for c in list(o.children_recursive):bpy.data.objects.remove(c,do_unlink=True)
 bpy.data.objects.remove(o,do_unlink=True)
def root(n,pos,kind=None,mass=.2,parent=None):
 o=bpy.data.objects.new(n,None);s.collection.objects.link(o);o.parent=parent;o.location=pos;o['sim_body']=True;o['task_instance']=n;o['hb_body_id']=n;o['mass']=mass;o['hb_friction']=(1.,.008,.0003)
 if kind:o['sim_joint']=kind
 O[n]=o;return o
def mat(n,c,rough=.5,metal=0):
 m=bpy.data.materials.get('REV29_'+n) or bpy.data.materials.new('REV29_'+n);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*c,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal;return m
black=mat('graphite',(.025,.032,.038),.65);steel=mat('brushed_steel',(.42,.46,.49),.28,.85);white=mat('ivory',(.73,.76,.73));rubber=mat('rubber',(.016,.019,.022),.86);red=mat('cola_red',(.52,.015,.008),.38);amber=mat('cola_PET',(.085,.035,.012),.24);paper=mat('carton',(.54,.32,.14),.86);cream=mat('label_cream',(.87,.84,.70),.7)
def shape(o,n,pos,dim,ma,typ='box',visual=False):
 if typ in ['box','cylinder']:
  if typ=='box':
   verts=[(x,y,z) for x in [-.5,.5] for y in [-.5,.5] for z in [-.5,.5]];faces=[(0,4,6,2),(1,3,7,5),(0,1,5,4),(2,6,7,3),(0,2,3,1),(4,5,7,6)]
  else:
   N=48;verts=[(math.cos(j*math.tau/N),math.sin(j*math.tau/N),z) for z in [-1,1] for j in range(N)];faces=[tuple(range(N-1,-1,-1)),tuple(range(N,2*N))]+[(j,(j+1)%N,(j+1)%N+N,j+N) for j in range(N)]
  me=bpy.data.meshes.new(n);me.from_pydata(verts,[],faces);me.update();c=bpy.data.objects.new(n,me);s.collection.objects.link(c)
 else:
  bpy.ops.mesh.primitive_uv_sphere_add(segments=32,ring_count=16,radius=1);c=bpy.context.object
 c.name=n;c.parent=o;c.location=pos;c.scale=Vector(dim) if typ=='box' else Vector(dim)/2;c.data.materials.append(ma)
 if typ!='box':c['hb_collision_type']='cylinder' if typ=='cylinder' else 'ellipsoid'
 else:
  # Applied dimensions give bevel a physical millimeter scale.
  for v in c.data.vertices:v.co*=c.scale
  c.scale=(1,1,1);mod=c.modifiers.new('Manufactured edge radius','BEVEL');mod.width=min(.006,min(dim)*.18);mod.segments=3
 if visual:c['hb_no_collision']=True
 for f in c.data.polygons:f.use_smooth=typ!='box'
 return c
def bar(o,n,a,b,r,ma,visual=False):
 a,b=Vector(a),Vector(b);c=shape(o,n,(a+b)/2,(r*2,r*2,(b-a).length),ma,'cylinder',visual);c.rotation_mode='QUATERNION';c.rotation_quaternion=(b-a).to_track_quat('Z','Y');return c
def lathe(o,n,profile,ma):
 N=64;verts=[(r*math.cos(j*math.tau/N),r*math.sin(j*math.tau/N),z) for r,z in profile for j in range(N)];faces=[]
 for i in range(len(profile)-1):
  for j in range(N):faces.append((i*N+j,i*N+(j+1)%N,(i+1)*N+(j+1)%N,(i+1)*N+j))
 me=bpy.data.meshes.new(n);me.from_pydata(verts,[],faces);me.update();c=bpy.data.objects.new(n,me);s.collection.objects.link(c);c.parent=o;c.data.materials.append(ma);c['hb_no_collision']=True
 for f in me.polygons:f.use_smooth=True
 return c
def bottle(o):
 clear(o);o['mass']=.52;o['hb_friction']=(1.15,.012,.0004);o['grasp']=(0,0,.11);o['asset_id']='beverage_bottle_500ml'
 lathe(o,'Contoured beverage PET body',[(0,0),(.032,0),(.040,.008),(.041,.025),(.039,.045),(.038,.065),(.042,.09),(.042,.16),(.038,.18),(.030,.195),(.017,.208),(.016,.228),(0,.228)],amber)
 for r,z,h in [(.038,.035,.07),(.042,.12,.10),(.032,.185,.03),(.016,.215,.03)]:
  c=shape(o,'Bottle collision hull',(0,0,z),(r*2,r*2,h),amber,'cylinder');c['hb_collision_only']=True;c.hide_render=True
 lathe(o,'Printed beverage label',[(.0424,.089),(.0424,.153)],red)
 shape(o,'Screw cap',(0,0,.233),(.036,.036,.021),red,'cylinder')
 for i in range(24):
  a=i*math.tau/24;shape(o,'Cap knurl',(math.cos(a)*.018,math.sin(a)*.018,.233),(.0015,.0015,.017),red,visual=True)
 for z in [.027,.046,.069]:lathe(o,'PET grip rib',[(.039,z-.002),(.041,z),(.039,z+.002)],amber)
 # Generic original label text, inspired by beverage packaging, no copied trademark.
 cu=bpy.data.curves.new('COLA label','FONT');cu.body='COLA';cu.align_x='CENTER';cu.size=.026;tx=bpy.data.objects.new('COLA printed label',cu);s.collection.objects.link(tx);tx.parent=o;tx.location=(0,-.0428,.112);tx.rotation_euler=(math.pi/2,0,0);cu.materials.append(cream);tx['hb_no_collision']=True
 return o
def carton(o,dim=(.12,.16,.22),mass=.35):
 clear(o);o['mass']=mass;o['hb_friction']=(1.05,.012,.0005);o['grasp']=(0,0,dim[2]/2);x,y,z=dim
 shape(o,'Paperboard folded carton',(0,0,z/2),dim,paper);shape(o,'Printed product label',(0,-y/2-.0005,z*.55),(x*.8,.001,z*.65),cream,visual=True);shape(o,'Top folding seam',(0,0,z+.0005),(.002,y*.9,.001),black,visual=True)
 for i in range(15):shape(o,'Printed barcode',(x*(-.32+i*.045),-y/2-.0012,z*.22),(.001+(i%3)*.0005,.001,z*.13),black,visual=True)
 return o
def deform(o,fn):
 for c in own(o):
  if c.type!='MESH':continue
  T=o.matrix_world.inverted()@c.matrix_world;inv=T.inverted();c.data=c.data.copy()
  for v in c.data.vertices:v.co=inv@Vector(fn(T@v.co))
  c.data.update()
def move(n,pos,quat=(1,0,0,0)):
 o=O[n];o.location=pos;o.rotation_mode='QUATERNION';o.rotation_quaternion=quat
 for poses in res.values():
  if n in poses:poses[n]={'position':list(pos),'quaternion':list(quat)}
def reset(t,n,pos,quat=(1,0,0,0)):res.setdefault(t,{})[n]={'position':list(pos),'quaternion':list(quat)}
def spawn(t,xy,yaw):sp[t]={'xy':list(xy),'yaw':yaw,'operation_side':'authored revision 20261029'}
def stable_toy(n,pos):
 o=O[n];move(n,pos);o['hb_friction']=(1.2,.01,.0004)
 # Flat plush foot soles, not a hidden weld, make upright placement stable.
 for c in own(o):
  if 'foot' in c.name.lower():
   c['hb_no_collision']=True
   x=c.location.x;z=max(.008,c.location.z-c.dimensions.z/2+.008)
   shape(o,'Flat plush foot sole',(x,-.014,z),(c.dimensions.x*.9,.095,.016),cream)
 o['grasp']=(0,0,.14)
def wheel(parent,n,pos,r=.075,width=.04):
 w=root(n,pos,'hinge',.16,parent);w['axis']=(0,1,0);w['limited']=False;w['range']=(-180,180);w['damping']=.0005;w['frictionloss']=.0001;w['hb_friction']=(.9,.001,.00005)
 c=shape(w,'Vertical rubber rolling tire',(0,0,0),(2*r,2*r,width),rubber,'cylinder');c.rotation_euler.x=math.pi/2
 c=shape(w,'Wheel metal hub',(0,0,0),(r*.8,r*.8,width+.002),steel,'cylinder',True);c.rotation_euler.x=math.pi/2
 return w
if key in ['reference_apartment']:
 ref=key=='reference_apartment';stable_toy('H_doll_floor',(2.9,7.25,.001) if ref else (2.65,6.8,.001));stable_toy('H_doll_large',(1.0,10.35,.001) if ref else (7.15,4.0,.001))
 stable_toy('H_doll_small',(.70,10.02,.561) if ref else (8.88,4.43,.561))
 # Real hollow step-bin, scaled to preserve the reachable 48 cm opening height.
 b=O['H_trash'];clear(b);b.location.z=0;b['hb_friction']=(1.,.01,.0004);b['reference_url']='https://www.simplehuman.com/products/rectangular-liner-pocket-step-can-45l'
 shape(b,'Recessed rubber plinth',(0,0,.025),(.32,.32,.05),rubber)
 shape(b,'Inner removable bucket floor',(0,0,.06),(.29,.28,.018),black)
 for sign in [-1,1]:
  shape(b,'Brushed steel side',(sign*.158,0,.265),(.016,.32,.43),steel)
  shape(b,'Brushed steel front rear',(0,sign*.153,.265),(.30,.014,.43),steel)
  shape(b,'Black liner retaining rim',(sign*.151,0,.478),(.022,.32,.018),black)
  shape(b,'Black liner retaining rim',(0,sign*.151,.478),(.30,.022,.018),black)
 shape(b,'Rear hinge cover',(0,.175,.455),(.22,.04,.06),black)
 lid=O['H_trash_lid'];clear(lid);lid.location=(0,.16,.49);shape(lid,'Rounded brushed lid',(0,-.16,0),(.35,.35,.022),steel);shape(lid,'Lid underside gasket',(0,-.16,-.012),(.31,.31,.008),black);lid['mass']=.35
 pedal=O['H_trash_pedal'];clear(pedal);pedal.location=(0,0,.08);shape(pedal,'Wide nonslip foot pedal',(0,-.205,0),(.20,.16,.018),black);shape(pedal,'Steel pedal lever',(0,-.09,-.005),(.07,.16,.018),steel)
 for i in range(7):shape(pedal,'Pedal traction rib',(-.084+i*.028,-.205,.011),(.008,.11,.004),rubber,visual=True)
 bottle(O['H_bottle']);move('H_bottle',(6.24,4.85,.7601) if ref else (8.44,7.17,.7601))
 # Rebuild washer door without any artificial protruding grip, preserving its hinge.
 door=O['washer_door_0'];clear(door);door['axis']=(0,0,-1);door['range']=(0,88);door['mass']=.65;door['grasp']=(.435,-.025,0)
 for i in range(48):
  a=(i+.5)*math.tau/48;c=shape(door,'Handleless washer door rim',(.23+.225*math.cos(a),0,.225*math.sin(a)),(.028,.035,.033),steel);c.rotation_euler.y=-a
 c=shape(door,'Washer recessed glass',(.23,.007,0),(.408,.408,.02),mat('smoke_glass',(.07,.11,.13),.17),'cylinder');c.rotation_euler.x=math.pi/2
 # Fruit remains a free body on an actual interior shelf.
 move('H_fruit',(7.94,3.2,.4576) if ref else (9.92,9.67,1.1676));O['H_fruit']['mass']=.15
elif key=='office':
 for n,o in list(O.items()):
  if o.get('asset_id')!='file_box':continue
  if n.startswith('O04_file_') and int(n[-2:])>=4:delete(o);continue
  for c in list(own(o)):
   if any(t in c.name.lower() for t in ['dex3','standoff','finger pull']):bpy.data.objects.remove(c,do_unlink=True)
  deform(o,lambda v:(v.x*.66,v.y,v.z));o['mass']=.22;o['hb_friction']=(1.2,.012,.0005);o['grasp']=(0,-.12,.18)
 for i in range(4):move(f'O04_file_{i:02}',(2.32+i*.054,5.74,.6601))
 angle=math.radians(-16);move('O16',(2.61,5.74,.6671),(math.cos(angle/2),0,math.sin(angle/2),0))
 # Three usable drawers and a clear top beside desk O01.
 cabinet=root('O18',(2.32,2.30,0),mass=14);cabinet['asset_id']='three_drawer_pedestal'
 for x in [-.26,.26]:shape(cabinet,'Pedestal side',(x,0,.32),(.02,.50,.64),white)
 shape(cabinet,'Pedestal back',(0,.24,.32),(.52,.02,.64),white);shape(cabinet,'Pedestal top',(0,0,.65),(.56,.54,.02),white)
 for i in range(3):
  z=.04+i*.20;drawer=root(f'O18_drawer_{i}',(0,0,z),'slide',1.2,cabinet);drawer['axis']=(0,-1,0);drawer['range']=(0,.32);drawer['grasp']=(0,-.27,.10)
  shape(drawer,'Drawer bottom',(0,0,.012),(.49,.44,.024),white);shape(drawer,'Drawer front',(0,-.24,.10),(.50,.024,.185),white)
  for x in [-.235,.235]:shape(drawer,'Drawer side',(x,0,.09),(.018,.44,.16),white)
  shape(drawer,'Drawer back',(0,.21,.09),(.47,.018,.16),white);bar(drawer,'Recessed drawer grip',(-.09,-.268,.10),(.09,-.268,.10),.008,steel)
 move('O08',(2.32,2.30,.6601));spawn('O05',(2.45,1.55),math.pi/2)
 # Cushion stood on its narrow edge, with support height derived from its transformed bound.
 o=O['O09'];o.rotation_mode='XYZ';o.rotation_euler=(math.pi/2,0,0);o.location=(4.1,1.05,0);bpy.context.view_layer.update();lowest=min((c.matrix_world@Vector(v)).z for c in own(o) for v in c.bound_box);o.location.z-=lowest;o['hb_friction']=(1.2,.01,.0004)
 # Both work chairs share the same curved mesh-back geometry. S02 is the window-side task chair.
 for n in ['O07','S02']:
  o=O[n]
  for c in list(o.children_recursive):
   if c.name in bpy.data.objects:bpy.data.objects.remove(c,do_unlink=True)
  o['sim_joint']='free';o['mass']=8.;o['grasp']=(0,.24,.88);o['reference_url']='https://www.hermanmiller.com/products/seating/office-chairs/aeron-chair/'
  bar(o,'Gas lift',(0,0,.12),(0,0,.44),.027,steel);shape(o,'Tilt mechanism',(0,.025,.405),(.24,.23,.06),black)
  for i in range(5):
   a=i*math.tau/5;end=Vector((.30*math.cos(a),.30*math.sin(a),.075));bar(o,'Five star base',(0,0,.16),end,.022,black)
   # Wheel cylinders have horizontal axle; joints are unlimited.
   wheel(o,n+'_wheel_'+str(i),end-Vector((0,0,.025)),.05,.035)
  # Curved mesh surfaces, open woven appearance and tubular perimeter.
  for part in ['seat','back']:
   def point(u,v):return (u*.24,v*.23,.465+.025*(u*u+v*v)) if part=='seat' else (u*(.24-.035*v*v),.22+.07*v-.025*(1-u*u),.53+.52*v)
   for axis in [0,1]:
    for i in range(29):
     t=-1+i/14 if axis==0 else i/28
     if part=='seat':t=-1+i/14
     pts=[]
     for j in range(15):
      u=-1+j/7;v=(j/14 if part=='back' else u)
      pts.append(point(t,v) if axis==0 else point(u,t))
     for a,b in zip(pts,pts[1:]):bar(o,'Woven ergonomic mesh',a,b,.0009,black,True)
   limits=[(-1,0 if part=='back' else -1),(1,0 if part=='back' else -1),(1,1),(-1,1)]
   for i in range(4):
    a,b=limits[i],limits[(i+1)%4];pts=[point(a[0]+(b[0]-a[0])*j/12,a[1]+(b[1]-a[1])*j/12) for j in range(13)]
    for aa,bb in zip(pts,pts[1:]):bar(o,'Curved ergonomic perimeter',aa,bb,.014,black)
  shape(o,'Lumbar support',(0,.275,.70),(.26,.032,.07),black)
  for x in [-.285,.285]:
   bar(o,'Armrest support',(x,.1,.43),(x,.10,.67),.018,black);shape(o,'Soft adjustable arm pad',(x,.0,.69),(.075,.29,.035),black)
 spawn('O06',(4.45,3.12),math.pi/2)
 # Robot written with individually erasable ink cells, physical-contact gated.
 for o in [o for o in s.objects if str(o.get('task_instance','')).startswith('WB_MARK_')]:delete(o)
 glyphs={'R':['11110','10001','10001','11110','10100','10010','10001'],'o':['00000','00000','01110','10001','10001','10001','01110'],'b':['10000','10000','10110','11001','10001','10001','11110'],'t':['00100','00100','11111','00100','00100','00101','00010']}
 for ci,char in enumerate('Robot'):
  for ri,line in enumerate(glyphs[char]):
   for co,v in enumerate(line):
    if v=='1':
     mark=root(f'WB_MARK_{ci}_{ri}_{co}',(-.22+(ci*6+co)*.016,-.044,.32+(6-ri)*.019),parent=O['O05']);shape(mark,'Robot erasable ink',(0,0,0),(.016,.001,.019),black,visual=True)
elif key=='retail':
 # Convert decorative stock into separately authored physical inventory as well.
 stocknames=['PET body','Neck','Printed wrap label','Rounded bottle shoulder','Screw cap','Cap knurl ring','Folding carton','Printed front','Top closure seam']
 stock=[]
 for base in list(O.values()):
  if base.get('asset_id') not in ['retail_shelf','retail_island','fridge']:continue
  candidates=[c for c in own(base) if any(c.name.split('.')[0]==x for x in stocknames)]
  for c in candidates:
   kind='bottle' if c.name.split('.')[0]=='PET body' else 'box' if c.name.split('.')[0]=='Folding carton' else None
   if kind:
    pts=[c.matrix_world@Vector(v) for v in c.bound_box];lo=Vector([min(v[i] for v in pts) for i in range(3)]);hi=Vector([max(v[i] for v in pts) for i in range(3)]);stock.append((kind,((lo.x+hi.x)/2,(lo.y+hi.y)/2,lo.z),c.matrix_world.to_quaternion()))
  for c in candidates:bpy.data.objects.remove(c,do_unlink=True)
 for i,(kind,pos,q) in enumerate(stock):
  o=root(f'SHOP_STOCK_{i:03}',pos,'free',.52 if kind=='bottle' else .35);o['asset_id']='bottle' if kind=='bottle' else 'product_box'
  # Upright profiles use world Z, boxes inherit shelf-facing yaw only.
  if kind=='box':o.rotation_euler.z=q.to_euler().z
 for o in list(O.values()):
  if o.get('asset_id')=='bottle':bottle(o)
  elif o.get('asset_id')=='product_box':carton(o)
 for n in ['R07','R08','R13']:
  o=O[n];deform(o,lambda v:(v.x,v.y,v.z if v.z<.018 else .018+(v.z-.018)*.60));o['grasp']=(0,0,.018+(float(o['grasp'][2])-.018)*.60);o['mass']=.40;o['hb_friction']=(1.1,.01,.0004)
 move('R08',(9.24,1.93,.7401));move('R09',(9.18,2.38,.7401));move('R10',(9.17,2.70,.7401))
 move('R11',(2.78,7.22,.2501));spawn('R06',(2.78,6.55),math.pi/2)
 # Larger products remain separated inside the shallower basket.
 for n,x in [('R20',3.75),('R23',3.91),('R21',4.075)]:reset('R10',n,(x,1.60,.0261))
elif key=='factory':
 for o in O.values():
  o['hb_friction']=(.9,.008,.0003)
  if o.get('sim_joint')=='free' and 'mass' not in o:o['mass']=.5
 # Raise the pallet using solid support blocks, keeping its deck and stock together.
 pallet=O['S20'];pallet.location.z+=.22
 for x in [-.45,0,.45]:shape(pallet,'Pallet riser block',(x,0,-.11),(.10,.80,.22),paper)
 for n in ['S21_0.6','S21_1.15']:O[n].location.z+=.22
 for n,pos in [('F08',(.62,5.18,.3441)),('F11',(1.20,5.18,.3441))]:
  carton(O[n],(.48,.34,.32),1.8);move(n,pos);O[n]['handleless']=True
 res.pop('I07',None)
 for n in ['F13','F14','F15']:res.get('I10',{}).pop(n,None)
 spawn('I07',(.62,4.52),math.pi/2);spawn('I10',(1.20,4.52),math.pi/2)
 for n in ['F05','F06']:
  o=O[n];old=[c for c in o.children if c.get('sim_body') and 'wheel' in c.name.lower()]
  for j,w in enumerate(old):
   pos=tuple(w.location);delete(w);wheel(o,n+'_wheel_'+str(j),pos)
 s['hb_cart_axis_rule']='Wheel axle local Y; rolling direction local X; unlimited hinge; cylindrical collision.'
s['hb_task40_resets']=json.dumps(res);s['hb_task40_robot_spawns']=json.dumps(sp);s['hb_revision_20261029']='Task geometry, stock, upright placement and rolling mechanisms';bpy.context.view_layer.update();bpy.ops.wm.save_as_mainfile(filepath=str(p));print('AUTHORED',key,flush=True)
