import bpy,math
from pathlib import Path
R=Path(__file__).resolve().parents[2]
for key in ['reference_apartment']:
 p=R/'source/blender_master'/f'{key}.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
 if s.get('hb_trash_shell29'):continue
 o=next(o for o in s.objects if o.get('task_instance')=='H_trash');ma=next(c.active_material for c in o.children if c.name.startswith('Brushed steel side'));rub=next(c.active_material for c in o.children if c.name.startswith('Recessed rubber plinth'))
 for c in list(o.children):
  if c.name.startswith('Recessed rubber plinth'):bpy.data.objects.remove(c,do_unlink=True)
  elif c.name.startswith('Brushed steel'):
   c['hb_collision_only']=True;c.hide_render=True
 for name,pos,dim in [('left',(-.13,0,.025),(.06,.32,.05)),('right',(.13,0,.025),(.06,.32,.05)),('rear',(0,.12,.025),(.20,.08,.05))]:
  bpy.ops.mesh.primitive_cube_add(size=1);c=bpy.context.object;c.name='Split pedal clearance plinth '+name;c.parent=o;c.location=pos;c.scale=dim;c.data.materials.append(rub)
 # Rounded rectangular stainless shell with inner return, open upper mouth.
 verts=[];N=12;count=4*N
 for w,d,r,z in [(.332,.320,.035,.05),(.332,.320,.035,.48),(.312,.300,.025,.48),(.312,.300,.025,.05)]:
  for k,(cx,cy) in enumerate([(w/2-r,d/2-r),(-w/2+r,d/2-r),(-w/2+r,-d/2+r),(w/2-r,-d/2+r)]):
   for j in range(N):
    a=(k*N+j)*math.tau/count;verts.append((cx+r*math.cos(a),cy+r*math.sin(a),z))
 faces=[]
 for ring in range(3):
  for j in range(count):faces.append((ring*count+j,ring*count+(j+1)%count,(ring+1)*count+(j+1)%count,(ring+1)*count+j))
 me=bpy.data.meshes.new('Rounded stainless shell');me.from_pydata(verts,[],faces);me.update();c=bpy.data.objects.new('Continuous rounded stainless shell',me);s.collection.objects.link(c);c.parent=o;me.materials.append(ma);c['hb_no_collision']=True
 for f in me.polygons:f.use_smooth=True
 s['hb_trash_shell29']=True;bpy.ops.wm.save_as_mainfile(filepath=str(p))
