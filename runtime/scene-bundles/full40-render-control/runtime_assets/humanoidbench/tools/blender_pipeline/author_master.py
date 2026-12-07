"""One-time authoring migration. Saved .blend files become the sole scene authority."""
import bpy,json,sys,math
from pathlib import Path
from mathutils import Matrix,Vector,Quaternion
R=Path(__file__).resolve().parents[2];key=sys.argv[1]
bpy.ops.wm.open_mainfile(filepath=str(R/'models'/f'{key}.blend'),load_ui=False,use_scripts=False)
scene=bpy.context.scene;seed=json.loads((R/'source/migration_baseline'/key/'physics_seed.json').read_text());changes=[]
def empty(name,parent=None):
 o=bpy.data.objects.new(name,None);scene.collection.objects.link(o);o.parent=parent;return o
def cube(name,dim,pos,mat,parent=None):
 bpy.ops.mesh.primitive_cube_add(size=1);o=bpy.context.object;o.name=name;o.parent=parent;o.location=pos;o.scale=dim
 if mat in bpy.data.materials:o.data.materials.append(bpy.data.materials[mat])
 return o
def delete_tree(o):
 for child in list(o.children_recursive):bpy.data.objects.remove(child,do_unlink=True)
 bpy.data.objects.remove(o,do_unlink=True)
def keep_parent(o,parent):
 world=o.matrix_world.copy();o.parent=parent;o.matrix_world=world
if key in ['reference_apartment']:
 roots={}
 for data in seed['bodies']:
  o=empty('HB_'+data['name']);o['sim_body']=True;o['task_instance']=data['name'];o['hb_seed']=json.dumps(data);o['mass']=data['mass'];o['hb_joints']=json.dumps(data['joints']);o['hb_collisions']=json.dumps(data['collisions']);o['hb_sites']=json.dumps(data['sites'])
  if data['joints']:o['sim_joint']=data['joints'][0]['type']
  o.matrix_world=Matrix.LocRotScale(Vector(data['worldpos']),Quaternion(data['worldquat']),Vector((1,1,1)));roots[data['name']]=o
 for data in seed['bodies']:
  if data['name']!='world':keep_parent(roots[data['name']],roots[data['parent']])
 for o in list(scene.objects):
  if o.type=='MESH' and o.get('MuJoCo_body') in roots:keep_parent(o,roots[o['MuJoCo_body']])
 for g in seed['missing_visuals']:
  typ=g['type']
  if typ=='mesh':
   me=bpy.data.meshes.new(g['name']);me.from_pydata(g['vertices'],[],g['faces']);me.update();o=bpy.data.objects.new(g['name'],me);scene.collection.objects.link(o)
   if g.get('uvs'):
    uv=me.uv_layers.new(name='UVMap')
    for face,ids in zip(me.polygons,g['uv_faces']):
     for li,idx in zip(face.loop_indices,ids):uv.data[li].uv=g['uvs'][max(idx,0)]
  elif typ in ['box','plane']:
   o=cube(g['name'],[2*x for x in g['size']] if typ=='box' else [30,30,.02],[0,0,0],'')
  elif typ in ['sphere','ellipsoid']:
   bpy.ops.mesh.primitive_uv_sphere_add(segments=20,ring_count=12,radius=1);o=bpy.context.object;o.scale=g['size'] if typ=='ellipsoid' else [g['size'][0]]*3
  elif typ in ['cylinder','capsule']:
   bpy.ops.mesh.primitive_cylinder_add(vertices=24,radius=g['size'][0],depth=2*g['size'][1]);o=bpy.context.object
  else:raise ValueError(typ)
  o.name=g['name'];scale=o.scale.copy();o.matrix_world=Matrix(g['worldmat']).to_4x4();o.matrix_world.translation=Vector(g['worldpos']);o.scale=scale;keep_parent(o,roots[g['body']]);o['MuJoCo_geom']=g['name'];o['MuJoCo_body']=g['body']
  mat=bpy.data.materials.get(g['material'])
  if mat is None:
   mat=bpy.data.materials.new(g['material'] or 'migrated_'+g['name']);mat.use_nodes=True;mat.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=g['rgba']
  if len(o.data.materials)==0:o.data.materials.append(mat)
 changes.append({'migrated_missing_visuals':len(seed['missing_visuals']),'physics_bodies':len(roots)})
else:
 # Commercial source already contains authored double doors and all task bodies.
 for o in scene.objects:
  if o.get('sim_body'):o['task_instance']=str(o.get('task_instance',o.name));o['hb_body_id']=str(o['task_instance'])
if key=='office':
 assert all(bpy.data.objects.get(n) for n in ['O03__file_cabinet_left','O03__file_cabinet_right'])
 changes.append({'left_cabinet':'two authored independent hinged doors'})
if key=='factory':
 removed=[]
 for o in list(scene.objects):
  if any(t in o.name.lower() for t in ['carry bracket','carry grip','carry bail','centered carry grip']):removed.append(o.name);bpy.data.objects.remove(o,do_unlink=True)
 for o in scene.objects:
  if o.get('asset_id') in ['carton','parts_bin','picking_bin']:o['grasp']=(0,-.1,.10);o['handleless']=True
 rack=bpy.data.objects['F30__parts_rack']
 for o in list(rack.children_recursive):bpy.data.objects.remove(o,do_unlink=True)
 rack.location=(11.25,2.8,0);rack['asset_id']='single_level_parts_display';rack['display_levels']=1
 cube('Single level display deck',(2.32,1.02,.04),(0,0,.75),'white',rack)
 for x in [-1.12,1.12]:
  for y in [-.46,.46]:cube('Display cabinet leg',(.055,.055,.73),(x,y,.365),'dark',rack)
 cube('Single layer front fascia',(2.32,.025,.09),(0,-.51,.70),'blue',rack)
 bpy.context.view_layer.update()
 for tier in range(3):
  for col in range(6):
   name=f'F30_bin_{tier}_{col}';bin=bpy.data.objects[name];old=bin.location.copy();new=Vector((11.25+(tier-1)*.32,2.8-(-.95+col*.38),.773));bin.location=new
   for layer in range(3):
    for j in range(4):
     part=bpy.data.objects[f'F30_part_{tier}_{col}_{layer}_{j}'];part.location+=new-old
 # Replace decorative shipping cartons with a complete grid of handleless stock.
 stocks=0
 for rack in [o for o in list(scene.objects) if o.get('asset_id')=='industrial_rack']:
  for old in [c for c in list(rack.children) if c.name.startswith('Stored shipping carton')]:delete_tree(old)
  bpy.context.view_layer.update();rotation=rack.matrix_world.to_quaternion();scale=rack.matrix_world.to_scale()
  for tier,z in enumerate([.15,.75,1.35,1.95]):
   for col in range(5):
    local=Vector((-.0+(col-2)*.61,.02,z+.002));pos=rack.matrix_world@local
    # Existing task cartons occupy two slots; preserve their task IDs.
    existing='F09__carton' if rack.name.startswith('F02') and tier==1 and col==1 else 'F10__carton' if rack.name.startswith('F04') and tier==1 and col==1 else None
    if existing and bpy.data.objects.get(existing):bpy.data.objects[existing].location=pos;continue
    name=f'STOCK_{rack["task_instance"]}_{tier}_{col}';o=empty(name);o.location=pos;o.rotation_mode='QUATERNION';o.rotation_quaternion=rotation;o['sim_body']=True;o['sim_joint']='free';o['task_instance']=name;o['asset_id']='handleless_carton';o['mass']=.45;o['grasp']=(0,-.2,.17);o['handleless']=True
    dims=(.55*abs(scale.x),.40*abs(scale.y),.33*abs(scale.z));cube('Handleless kraft carton',dims,(0,0,dims[2]/2),'kraft',o);cube('Carton sealing tape',(.055,dims[1]+.001,.001),(0,0,dims[2]+.0005),'paper',o);stocks+=1
 changes.append({'removed_handles':len(removed),'new_stock_cartons':stocks,'display_levels':1,'bins':18,'loose_parts':216})
# Persist authority/provenance and size inside the .blend, not in downstream renderer code.
folder=R/'source/migration_baseline'/key
size=json.loads((folder/'layout.json').read_text())['room_m'] if (folder/'layout.json').exists() else json.loads((folder/'scene_spec.json').read_text())['room']['size']
scene['hb_scene']=key;scene['hb_size']=size;scene['hb_pipeline']='Blender authoring -> MuJoCo MJCF and native Isaac USD';scene['hb_changes']=json.dumps(changes)
for o in scene.objects:
 if o.get('sim_body'):o['hb_body_id']=str(o.get('task_instance',o.name))
for im in bpy.data.images:
 if im.source=='FILE':
  try:im.pack()
  except RuntimeError:pass
bpy.context.view_layer.update();bpy.ops.wm.save_as_mainfile(filepath=str(R/'source/blender_master'/f'{key}.blend'))
print('MASTER_SAVED',key,changes,flush=True)
