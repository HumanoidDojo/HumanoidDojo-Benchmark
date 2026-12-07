"""Import actual manufacturer CAD into authoritative Blender; retain articulated physics."""
import bpy,json,math,bmesh
from pathlib import Path
from mathutils import Vector
R=Path(__file__).resolve().parents[2];P=R/'source/blender_master/office.blend';bpy.ops.wm.open_mainfile(filepath=str(P),load_ui=False,use_scripts=False);s=bpy.context.scene
if s.get('hb_wilkhahn_at'):raise SystemExit('already imported')
rows=json.loads((R/'source/external/wilkhahn_at/meshes.json').read_text())
def mat(n,c,rough,metal=0):
 m=bpy.data.materials.new(n);m.use_nodes=True;bs=m.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(*c,1);bs.inputs['Roughness'].default_value=rough;bs.inputs['Metallic'].default_value=metal;return m
fabric=mat('Wilkhahn AT charcoal fabric',(.045,.055,.064),.86);black=mat('Wilkhahn AT graphite polymer',(.022,.027,.032),.4);silver=mat('Wilkhahn AT satin metal',(.35,.37,.39),.28,.8);rubber=mat('Wilkhahn AT castor rubber',(.012,.014,.016),.8)
def mesh(n,vs,fs,par,ma,visual=True):
 me=bpy.data.meshes.new(n);me.from_pydata(vs,[],fs);me.update();ob=bpy.data.objects.new(n,me);s.collection.objects.link(ob);ob.parent=par;me.materials.append(ma);ob['hb_no_collision']=visual
 if visual:
  bm=bmesh.new();bm.from_mesh(me);bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=.00001);bm.to_mesh(me);bm.free()
  for p in me.polygons:p.use_smooth=True
 return ob
def box(n,pos,dim,par):
 vs=[(x/2,y/2,z/2) for x in [-1,1] for y in [-1,1] for z in [-1,1]];fs=[(0,4,6,2),(1,3,7,5),(0,1,5,4),(2,6,7,3),(0,2,3,1),(4,5,7,6)];o=mesh(n,vs,fs,par,black,False);o.location=pos;o.scale=dim;o.hide_render=True;o['hb_collision_only']=True;return o
def body(n,par,pos,axis,mass):
 o=bpy.data.objects.new(n,None);s.collection.objects.link(o);o.parent=par;o.location=pos
 for k,v in dict(sim_body=True,task_instance=n,sim_joint='hinge',axis=axis,limited=False,damping=.0005,frictionloss=.0001,mass=mass,hb_friction=[.9,.001,.00005]).items():o[k]=v
 return o
for root in [o for o in s.objects if o.get('task_instance') in ['S02','O07']]:
 name=root['task_instance']
 for c in list(root.children_recursive):bpy.data.objects.remove(c,do_unlink=True)
 root.location.z=.0003;root['asset_id']='Wilkhahn_187_AT_official_CAD';root['mass']=8.;root['grasp']=[0,.24,.88]
 for row in rows:
  i=row['id'];vs=[list(v) for v in row['vertices']]
  if i in [34,35,36]:continue # optional foot ring removed, standard desk height configuration
  for v in vs:
   if i<=31:v[2]-=.2
   elif i==32:v[2]=.1675+(v[2]-.1675)*(.2985-.1675)/(.4985-.1675)
  par=root
  if i>=39:
   w=i-39 if i<44 else 4
   if i<44:
    x=(min(v[0] for v in vs)+max(v[0] for v in vs))/2;y=(min(v[1] for v in vs)+max(v[1] for v in vs))/2
    sw=body(name+f'_wheel_{w}_swivel',root,(x,y,.0321 if w<4 else .030),(0,0,1),.04)
    wheel=body(name+f'_wheel_{w}',sw,(0,0,0),(1,0,0),.12)
    bpy.ops.mesh.primitive_cylinder_add(vertices=32,radius=.0321 if w<4 else .030,depth=.042);c=bpy.context.object;c.name=name+f'_wheel_{w}_collision';c.parent=wheel;c.location=(0,0,0);c.rotation_euler.y=math.pi/2;c.hide_render=True;c['hb_collision_only']=True;c['hb_collision_type']='cylinder';c.data.materials.append(rubber)
    # Castor forks swivel; circular tire geometry follows its rolling joint.
    origin=Vector(sw.location);low=[];high=[]
    for f in row['faces']:(low if max(vs[j][2] for j in f)<.05 else high).append(f)
    vv=[list(Vector(v)-origin) for v in vs]
    mesh(name+f'_AT_tire_{w}',vv,low,wheel,rubber);mesh(name+f'_AT_fork_{w}',vv,high,sw,black);continue
   else:
    par=next(o for o in s.objects if o.get('task_instance')==name+'_wheel_4_swivel');vs=[list(Vector(v)-par.location) for v in vs]
  ma=fabric if i in [0,1,12] else silver if i==32 else black
  mesh(name+f'_Wilkhahn_CAD_{i:02d}',vs,row['faces'],par,ma)
 box(name+'_seat_collision',(0,-.07,.46),(.46,.39,.075),root)
 for z,y in [(.61,.13),(.77,.18),(.93,.23)]:box(name+'_back_collision',(0,y,z),(.43,.055,.16),root)
 for x in [-.29,.29]:box(name+'_arm_collision',(x,-.045,.63),(.09,.20,.035),root)
 box(name+'_base_collision',(0,0,.12),(.13,.13,.12),root)
s['hb_wilkhahn_at']=True;bpy.ops.wm.save_as_mainfile(filepath=str(P))
