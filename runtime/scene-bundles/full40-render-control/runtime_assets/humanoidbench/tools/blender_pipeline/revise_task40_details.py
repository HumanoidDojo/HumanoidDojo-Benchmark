"""Source edits: open file rack, reachable ink and warehouse frame trims."""
import bpy,json,math
from mathutils import Matrix,Vector,Quaternion
from pathlib import Path
R=Path(__file__).resolve().parents[2]
for key in ['office','factory']:
 p=R/'source/blender_master'/f'{key}.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
 if s.get('hb_details_revision')=='20261026b':continue
 O={o.get('task_instance',o.name):o for o in s.objects if o.get('sim_body')}
 if key=='office':
  removed=set()
  for name in ['O04__office_storage_left','O04__office_storage_right']:
   ob=O[name];removed.add(name)
   for c in list(ob.children_recursive):bpy.data.objects.remove(c,do_unlink=True)
   bpy.data.objects.remove(ob,do_unlink=True)
  excludes=json.loads(s.get('hb_contact_exclusions','[]'));s['hb_contact_exclusions']=json.dumps([pair for pair in excludes if not removed.intersection(pair)])
  o=O['O16']
  for c in list(o.children):
   if 'Dex3' in c.name or 'Handle standoff' in c.name:bpy.data.objects.remove(c,do_unlink=True)
  o['grasp']=(0,-.14,.19)
  for i in range(9):
   clone=o.copy();clone.name=f'O04_file_{i:02}';s.collection.objects.link(clone)
   clone['task_instance']=clone.name;clone['hb_body_id']=clone.name;clone.location=(2.31+i*.079,5.74,.6605)
   for c in o.children:
    ch=c.copy();ch.data=c.data.copy();s.collection.objects.link(ch);ch.parent=clone
  o.location=(3.121,5.74,.6733);o.rotation_euler.y=math.radians(-20)
  # World 0.98--1.10 m, 0.40 m wide: compact horizontal wipe band.
  marks=sorted([o for o in s.objects if str(o.get('task_instance','')).startswith('WB_MARK_')],key=lambda o:o['task_instance'])
  for ob in marks:
   row,col=map(int,ob['task_instance'].removeprefix('WB_MARK_').split('_'))
   ob.location.x=-.20+col*.05;ob.location.z=.32+row*.04
  s['hb_whiteboard_wipe_region']=json.dumps({'world_height_m':[.98,1.10],'local_x_m':[-.20,.20],'purpose':'G1 standing reach; erase only on physical board contact'})
  O['O04']['asset_id']='open_file_shelving'
 else:
  root=O['F07'];ma=next(c.active_material for c in root.children_recursive if c.type=='MESH' and c.active_material)
  for n,pos,dim in [('left',(10.225,5.65,1.055),(.07,.04,2.11)),('right',(11.282,5.65,1.055),(.064,.04,2.11)),('header',(10.752,5.65,2.1075),(1.124,.04,.025))]:
   bpy.ops.mesh.primitive_cube_add(size=1);c=bpy.context.object;c.name='Warehouse frame trim '+n;c.parent=root;c.matrix_world=Matrix.LocRotScale(Vector(pos),Quaternion((1,0,0,0)),Vector(dim));c.data.materials.append(ma)
 s['hb_details_revision']='20261026b';bpy.ops.wm.save_as_mainfile(filepath=str(p))
