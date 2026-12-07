import bpy,random
from pathlib import Path
from mathutils import Vector
R=Path(__file__).resolve().parents[2];p=R/'source/blender_master/reference_apartment.blend'
bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene;root=next(o for o in s.objects if o.get('task_instance')=='H_doll_floor')
if s.get('hb_puppy_ear_fur_v2') or any(o.name.startswith('Puppy ear velour fibers') for o in root.children_recursive):raise SystemExit('Already finished')
random.seed(77)
for o in list(root.children_recursive):
 if o.name.startswith('Puppy subtle brow'):bpy.data.objects.remove(o,do_unlink=True);continue
 if 'triangular leather nose' in o.name or 'inset almond eye' in o.name:
  for face in o.data.polygons:face.use_smooth=True
  sub=o.modifiers.new('Fine soft contour','SUBSURF');sub.levels=2
 if not o.name.startswith('Puppy folded spaniel ear'):continue
 ev=o.evaluated_get(bpy.context.evaluated_depsgraph_get());me=ev.to_mesh();me.calc_loop_triangles();tris=list(me.loop_triangles);v=[];f=[]
 for tri in random.choices(tris,weights=[t.area for t in tris],k=6000):
  a,b,c=[me.vertices[i].co for i in tri.vertices];u=random.random();w=random.random()
  if u+w>1:u=1-u;w=1-w
  pt=a+u*(b-a)+w*(c-a);n=tri.normal;t=n.cross(Vector((.3,.5,1))).normalized();k=len(v)
  v.extend([tuple(pt-t*.0002),tuple(pt+t*.0002),tuple(pt+n*random.uniform(.001,.002)+Vector((0,0,-.0006)))]);f.append((k,k+1,k+2))
 mesh=bpy.data.meshes.new('Ear fine pile');mesh.from_pydata(v,[],f);mesh.update();ob=bpy.data.objects.new('Puppy ear velour fibers',mesh);s.collection.objects.link(ob);ob.parent=o.parent;ob.data.materials.append(o.data.materials[0]);ob['hb_no_collision']=True;ev.to_mesh_clear()
s['hb_puppy_ear_fur_v2']=True
bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(p));bpy.data.libraries.write(str(R/'asset_library/prone_puppy/prone_puppy.blend'),{root,*root.children_recursive},fake_user=True)
