"""Blender-authoritative task layout revision. Run once per master; idempotent tag."""
import bpy,json,math,sys
from pathlib import Path
from mathutils import Vector
R=Path(__file__).resolve().parents[2];key=sys.argv[1];p=R/'source/blender_master'/f'{key}.blend'
bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
if s.get('hb_layout_revision')=='20261026':raise SystemExit('Already revised')
roots={o.get('task_instance',o.name):o for o in s.objects if o.get('sim_body')}
r=json.loads(s.get('hb_task40_resets','{}'));bind=json.loads(s.get('hb_task40_bindings','{}'))
def move(n,pos):roots[n].location=pos

def reset(t,n,pos,quat=(1,0,0,0)):
 r.setdefault(t,{})[n]={'position':pos,'quaternion':list(quat)}
def material(o):
 return next(c.active_material for c in o.children_recursive if c.type=='MESH' and c.active_material)
def clear(o):
 for c in list(o.children_recursive):bpy.data.objects.remove(c,do_unlink=True)
 if o.get('hb_seed'):del o['hb_seed']
def box(o,n,pos,dim,ma):
 bpy.ops.mesh.primitive_cube_add(size=1);c=bpy.context.object;c.name=n;c.parent=o;c.location=pos;c.scale=dim;c.data.materials.append(ma)
 mod=c.modifiers.new('Rounded molded edges','BEVEL');mod.width=.006;mod.segments=3
 return c
def basket(n,dim):
 o=roots[n];ma=material(roots.get('O12',o));clear(o);w,d,h=dim;t=.012
 box(o,n+'_base',(0,0,t/2),(w,d,t),ma)
 for sign in [-1,1]:
  box(o,n+'_long_wall',(0,sign*(d-t)/2,h/2),(w,t,h),ma)
  # End wall built around a genuine long recessed hand opening (no handle).
  yhole=d*.55;zlo=h*.64;zhi=h*.86
  box(o,n+'_grip_lower',(sign*(w-t)/2,0,zlo/2),(t,d,zlo),ma)
  box(o,n+'_grip_upper',(sign*(w-t)/2,0,(zhi+h)/2),(t,d,h-zhi),ma)
  for side in [-1,1]:box(o,n+'_grip_end',(sign*(w-t)/2,side*(d+yhole)/4,(zlo+zhi)/2),(t,(d-yhole)/2,zhi-zlo),ma)
 o['grasp']=(0,0,h*.65)
def vessel(n,profile,handle=False):
 o=roots[n];ma=material(o);clear(o);verts=[];faces=[];N=96
 for rad,z in profile:
  verts.extend([(rad*math.cos(2*math.pi*j/N),rad*math.sin(2*math.pi*j/N),z) for j in range(N)])
 for i in range(len(profile)-1):
  for j in range(N):faces.append((i*N+j,i*N+(j+1)%N,(i+1)*N+(j+1)%N,(i+1)*N+j))
 me=bpy.data.meshes.new(n+'_ceramic');me.from_pydata(verts,[],faces);me.update();c=bpy.data.objects.new(n+'_glazed_surface',me);s.collection.objects.link(c);c.parent=o;c.data.materials.append(ma);c['hb_no_collision']=True
 for f in me.polygons:f.use_smooth=True
 # Hollow physical shell with open mouth, not solid mesh bounding box.
 for i in range(1,6):
  z=(i-.5)*(.11 if handle else .075)/5
  rad=(.043 if handle else .046+.052*(z/.075)**.65)
  for j in range(24):
   a=j*2*math.pi/24;c=box(o,n+'_shell', (rad*math.cos(a),rad*math.sin(a),z),(.009,2*rad*math.sin(math.pi/24)*1.02,(.11 if handle else .075)/5),ma);c.rotation_euler.z=a
   c.hide_render=True;c['hb_collision_only']=True
 box(o,n+'_foot',(0,0,.006),(.065,.065,.012),ma)
 if handle:
  # Smooth swept oval handle; segment proxies retain the opening.
  verts=[];faces=[]
  for j in range(49):
   a=-math.pi/2+j*math.pi/48;cx=.041+.038*math.cos(a);cz=.057+.038*math.sin(a)
   for k in range(12):
    b=2*math.pi*k/12;verts.append((cx+.007*math.cos(b)*math.cos(a),.007*math.sin(b),cz+.007*math.cos(b)*math.sin(a)))
  for j in range(48):
   for k in range(12):faces.append((j*12+k,j*12+(k+1)%12,(j+1)*12+(k+1)%12,(j+1)*12+k))
  me=bpy.data.meshes.new(n+'_handle');me.from_pydata(verts,[],faces);c=bpy.data.objects.new(n+'_handle',me);s.collection.objects.link(c);c.parent=o;c.data.materials.append(ma);c['hb_no_collision']=True
  for f in me.polygons:f.use_smooth=True
  for j in range(12):
   a=-math.pi/2+(j+.5)*math.pi/12;c=box(o,n+'_handle_physics',(.041+.038*math.cos(a),0,.057+.038*math.sin(a)),(.016,.014,.016),ma);c.hide_render=True;c['hb_collision_only']=True
 o['grasp']=(0,0,.055 if handle else .04)
def scale_meshes(n,xyz):
 o=roots[n]
 for c in o.children:
  if c.type=='MESH':c.location=Vector([c.location[i]*xyz[i] for i in range(3)]);c.scale=Vector([c.scale[i]*xyz[i] for i in range(3)])

if key in ['reference_apartment']:
 vessel('H_bowl',[(0,0),(.035,0),(.043,.008),(.055,.022),(.078,.045),(.095,.069),(.098,.075),(.094,.079),(.09,.073),(.071,.045),(.047,.022),(.03,.014),(0,.014)])
 vessel('H_cup',[(0,0),(.034,0),(.041,.007),(.045,.105),(.044,.113),(.039,.113),(.038,.018),(.03,.012),(0,.012)],True)
 basket('H_toy_bin',(.44,.32,.23))
 if key=='reference_apartment':
  poses={'H_carton':(6.12,4.35,.766),'H_bowl':(6.20,3.02,.766),'H_cup':(6.24,3.65,.766),'H_bottle':(6.24,4.85,.766),'H_soap':(.55,3.32,.955),'H_doll_bed':(2.63,8.65,.61),'H_doll_floor':(2.9,7.25,.012),'H_toy_bin':(1.35,10.8,.012),'H_doll_large':(1.0,10.35,.012),'H_doll_small':(1.65,10.4,.012),'H_trash':(4.6,2.45,.012)}
  reset('H09','H_toy_bin',poses['H_toy_bin']);bind['toy_target']='left_desk'
 else:
  poses={'H_carton':(8.34,7.42,.766),'H_bowl':(8.42,8.20,.766),'H_cup':(8.46,7.85,.766),'H_bottle':(8.44,7.17,.766),'H_soap':(4.72,7.02,.925),'H_doll_bed':(1.23,7.6,.61),'H_doll_floor':(2.65,6.8,.012),'H_toy_bin':(6.8,4.5,.012),'H_doll_large':(6.8,3.9,.012),'H_doll_small':(6.8,3.5,.012),'H_trash':(7.2,6.4,.012)}
  # Bedroom target uses existing bedside table; keep all toys clear of bed perimeter.
  bind['toy_target']='master_bedside_a'
 for n,pos in poses.items():move(n,pos)
 reset('H03','H_soap',poses['H_soap'],(math.sqrt(.5),0,math.sqrt(.5),0))
 # H01 carries only the carton in its frontal approach lane.
 reset('H01','H_bottle',poses['H_bottle'])
elif key=='office':
 basket('O08',(.44,.32,.23));basket('O12',(.44,.32,.23))
 scale_meshes('O10',(1.35,1.35,1.5));scale_meshes('O09',(1,1,1.65))
 for n,pos in {'O10':(1.65,1.22,.752),'O12':(1.48,2.22,.752),'O11':(1.70,1.65,.752),'O13':(1.68,1.88,.752),'O08':(2.75,.65,.012)}.items():move(n,pos)
 # Board approaches a nearby dedicated small table, preserving board ink children.
 move('O05',(7.35,2.85,.66))
 # Use an existing desk by moving its root, then place eraser at its accessible edge.
 move('O02',(6.2,3.55,0))
 move('O14',(6.82,3.25,.752));reset('O03','O14',(6.82,3.25,.752))
 # Shorten storage cabinet double doors to lower compartment; upper shelf open.
 for n in ['O04__office_storage_left','O04__office_storage_right']:
  o=roots[n]
  for c in o.children:
   if c.type=='MESH':c.location.z*=.47;c.scale.z*=.47
  o['grasp']=tuple([0,0,.30])
 jr=json.loads(s.get('hb_task40_joint_resets','{}'));jr.pop('O04',None);s['hb_task40_joint_resets']=json.dumps(jr)
elif key=='retail':
 move('R10',(9.16,2.48,.852));reset('R09','R07',(3.12,1.45,.012))
elif key=='factory':
 for n,f in [('F13',1.6),('F14',1.7),('F15',1.7)]:scale_meshes(n,(f,f,f))
 for n,pos in {'F13':(1.35,1.68,.82),'F14':(1.78,1.68,.82),'F15':(2.16,1.68,.82),'F12':(2.65,1.76,.81),'F09':(1.69,7.93,.752),'F05':(3.65,2.05,.006),'F06':(2.35,4.8,.006),'F11':(.95,5.4,.13)}.items():move(n,pos)
 reset('I05','F10',(5.2,6.65,.77));reset('I10','F11',(.95,5.4,.13))
 # Move shelf inventory forward consistently, retaining shelf support and separation.
 for n,o in roots.items():
  if n.startswith('STOCK_F02_'):o.location.y-=.22
  if n.startswith('STOCK_F04_'):o.location.x-=.22
s['hb_task40_resets']=json.dumps(r);s['hb_task40_bindings']=json.dumps(bind)
s['hb_layout_revision']='20261026';s['hb_layout_notes']='Reachable table edges; bathroom soap; bedroom toys; recessed office bins; front shelf stock; workstation carts.'
bpy.context.view_layer.update();bpy.ops.wm.save_as_mainfile(filepath=str(p))
print('REVISED',key)
