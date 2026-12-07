"""Sculpt continuous prone spaniel surfaces in Blender, retaining authored physics."""
import bpy,math,random,json
from pathlib import Path
from mathutils import Vector
R=Path(__file__).resolve().parents[2]
bpy.ops.wm.open_mainfile(filepath=str(R/'source/blender_master/reference_apartment.blend'),load_ui=False,use_scripts=False)
s=bpy.context.scene;root=next(o for o in s.objects if o.get('task_instance')=='H_doll_floor');head=next(o for o in root.children if o.get('sim_body'))
if s.get('hb_puppy_sculpt_v2'):raise SystemExit('Already sculpted')
cream=bpy.data.materials['Puppy_cream_velour'];white=bpy.data.materials['Puppy_ivory_velour'];tan=bpy.data.materials['Puppy_caramel_velour'];dark=bpy.data.materials['Puppy_soft_nose'];eye=bpy.data.materials['Puppy_polished_eyes']
# Preserve every collider; make its old visual shape invisible.
visual=[]
for o in list(root.children_recursive):
 if o.type!='MESH':continue
 if o.get('hb_collision_only'):continue
 if not o.get('hb_no_collision'):
  proxy=o.copy();proxy.data=o.data.copy();s.collection.objects.link(proxy);proxy.name=o.name+' collision proxy';proxy['hb_collision_only']=True;proxy.hide_render=True
 visual.append(o)

def ell(name,parent,pos,size,mat):
 bpy.ops.mesh.primitive_uv_sphere_add(segments=32,ring_count=20)
 o=bpy.context.object;o.name=name;o.parent=parent;o.location=pos;o.scale=size;o.data.materials.append(mat);o['hb_no_collision']=True
 return o

def sculpt(obs,name,parent):
 bpy.ops.object.select_all(action='DESELECT')
 for o in obs:o.select_set(True)
 bpy.context.view_layer.objects.active=obs[0];bpy.ops.object.join();o=bpy.context.object
 # Apply parent-local transforms to mesh before remeshing, never move simulation roots.
 mat=o.matrix_basis.copy();o.data.transform(mat);o.matrix_basis.identity()
 mod=o.modifiers.new('Continuous sculpt voxel union','REMESH');mod.mode='VOXEL';mod.voxel_size=.0017;mod.use_smooth_shade=True;bpy.ops.object.modifier_apply(modifier=mod.name)
 mod=o.modifiers.new('Relax sculpt surface','SMOOTH');mod.factor=1.1;mod.iterations=7;bpy.ops.object.modifier_apply(modifier=mod.name)
 o.name=name;o['hb_no_collision']=True;o.data.materials.clear();o.data.materials.append(cream if parent==root else white);o.data.materials.append(tan)
 for p in o.data.polygons:
  p.use_smooth=True;c=p.center
  if parent==head and abs(c.y)>.037 and c.z>.017:p.material_index=1
  if parent==root and c.x<-.068 and c.z>.100:p.material_index=1
 bpy.ops.object.mode_set(mode='EDIT');bpy.ops.mesh.select_all(action='SELECT');bpy.ops.uv.smart_project(island_margin=.01);bpy.ops.object.mode_set(mode='OBJECT')
 return o
bodyparts=[o for o in visual if o.parent==root and any(x in o.name for x in ['narrow waist','extended foreleg','front paw','folded hind','hind paw'])]
bodyparts += [ell('shoulder transition',root,(.055,q*.049,.064),(.042,.028,.050),cream) for q in [-1,1]]
body=sculpt(bodyparts,'Puppy continuous sculpted torso and limbs',root)
# Less spherical skull, longer tapered nasal bridge; eyes sit in sockets.
hparts=[ell('cranial form',head,(.013,0,.023),(.063,.053,.052),white),ell('forehead bridge',head,(.052,0,.024),(.040,.032,.036),white),ell('tapered snout',head,(.078,0,.003),(.037,.027,.023),white)]
for q in [-1,1]:hparts.append(ell('jowl',head,(.075,q*.016,-.006),(.032,.019,.021),white))
h=sculpt(hparts,'Puppy sculpted skull and muzzle',head)
for o in visual:
 try:
  if o.name in bpy.data.objects and o!=body:bpy.data.objects.remove(o,do_unlink=True)
 except ReferenceError:pass
# Curved, thin, hanging ear shells with natural ripples rather than ellipsoids.
for q in [-1,1]:
 v=[];f=[];nr=20;nc=16
 for i in range(nr):
  t=i/(nr-1);width=.016+.019*math.sin(math.pi*t)**.7
  for j in range(nc):
   u=2*j/(nc-1)-1
   v.append((.008+u*width+.010*t,q*(.049+.026*math.sin(t*math.pi*.8)+.003*math.cos(u*math.pi*2)*t),.048-.118*t+.006*u*u))
 for i in range(nr-1):
  for j in range(nc-1):a=i*nc+j;f.append((a,a+1,a+1+nc,a+nc))
 me=bpy.data.meshes.new('ear sculpt');me.from_pydata(v,[],f);me.update();o=bpy.data.objects.new('Puppy folded spaniel ear',me);s.collection.objects.link(o);o.parent=head;o['hb_no_collision']=True;o.data.materials.append(tan)
 for p in me.polygons:p.use_smooth=True
 so=o.modifiers.new('Soft ear thickness','SOLIDIFY');so.thickness=.004
 su=o.modifiers.new('Ear smoothing','SUBSURF');su.levels=2
 ell('Puppy inset almond eye',head,(.064,q*.038,.035),(.007,.006,.005),eye)
 ell('Puppy subtle brow',head,(.059,q*.039,.042),(.014,.007,.004),tan)
# Broad triangular nose with two nostril depressions and small mouth line.
n=ell('Puppy triangular leather nose',head,(.109,0,.005),(.010,.015,.009),dark)
for vert in n.data.vertices:
 vert.co.y*=.72+.28*(vert.co.z+1)/2
for q in [-1,1]:ell('Puppy nostril',head,(.117,q*.007,.006),(.0012,.0034,.002),eye)
ell('Puppy mouth seam',head,(.105,0,-.014),(.001,.021,.001),dark)
# A swept tapered tail.
v=[];f=[]
for i in range(18):
 t=i/17;center=Vector((-.139-.028*math.sin(t*2.0),.024+t*.059,.071+.021*math.sin(t*math.pi)));rad=.013*(1-t)+.002
 for j in range(10):a=j*math.tau/10;v.append(tuple(center+Vector((rad*math.cos(a),0,rad*math.sin(a)))))
for i in range(17):
 for j in range(10):a=i*10+j;b=i*10+(j+1)%10;f.append((a,b,b+10,a+10))
me=bpy.data.meshes.new('tail');me.from_pydata(v,[],f);me.update();o=bpy.data.objects.new('Puppy tapered curled tail',me);s.collection.objects.link(o);o.parent=root;o.data.materials.append(cream);o['hb_no_collision']=True
# Short actual geometry fibers survive both exports (no particle system dependency).
random.seed(10609)
for surface,count in [(body,22000),(h,11000)]:
 me=surface.data;me.calc_loop_triangles();tris=list(me.loop_triangles);weights=[t.area for t in tris];v=[];f=[];mi=[]
 for tri in random.choices(tris,weights=weights,k=count):
  a,b,c=[me.vertices[i].co for i in tri.vertices];u=random.random();w=random.random()
  if u+w>1:u=1-u;w=1-w
  p=a+u*(b-a)+w*(c-a);normal=tri.normal;length=random.uniform(.0009,.0023);tangent=normal.cross(Vector((.3,.5,1))).normalized();base=len(v);width=.00023
  v.extend([tuple(p-tangent*width),tuple(p+tangent*width),tuple(p+normal*length+tangent*.0004)]);f.append((base,base+1,base+2));mi.append(me.polygons[tri.polygon_index].material_index)
 mesh=bpy.data.meshes.new('short pile fibers');mesh.from_pydata(v,[],f);mesh.update();ob=bpy.data.objects.new('Puppy fine short velour fibers',mesh);s.collection.objects.link(ob);ob.parent=surface.parent;ob['hb_no_collision']=True
 for m in me.materials:mesh.materials.append(m)
 for poly,idx in zip(mesh.polygons,mi):poly.material_index=idx
s['hb_puppy_sculpt_v2']=True
bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(R/'source/blender_master/reference_apartment.blend'))
bpy.data.libraries.write(str(R/'asset_library/prone_puppy/prone_puppy.blend'),{root,*root.children_recursive},fake_user=True)
print('Saved continuous sculpt and 33000 short fibers; physical proxies unchanged')
