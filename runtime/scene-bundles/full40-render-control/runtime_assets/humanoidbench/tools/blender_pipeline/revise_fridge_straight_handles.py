"""Straight round pulls and a 4 mm center seam; preserve all other appearance."""
import argparse,hashlib,json,math
from pathlib import Path
import bpy,numpy as np
from mathutils import Vector,Matrix
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]);p.add_argument('--report',type=Path,required=True);a=p.parse_args();R=a.root
bpy.ops.wm.open_mainfile(filepath=str(R/'source/blender_master/reference_apartment.blend'),load_ui=False,use_scripts=False);s=bpy.context.scene
assert s.get('hb_fridge_handle_revision')=='20261117' and s.get('hb_fridge_straight_revision')!='20261117'
doors=[bpy.data.objects['HB_fridge_door_'+str(i)] for i in range(2)];edge_names=['reference_apartment_details_visual_'+str(i) for i in [41,42,45,46]]
oldhandles=[bpy.data.objects['Fridge long curved pull '+str(i)] for i in range(2)]
excluded=set(edge_names+[o.name for o in doors+oldhandles]);old_material_names=set(bpy.data.materials.keys())
def serial(value):
 if isinstance(value,(str,int,float,bool,type(None))):return value
 try:return [serial(v) for v in value]
 except TypeError:return str(value)
def appearance_snapshot():
 h=hashlib.sha256()
 for o in sorted(s.objects,key=lambda o:o.name):
  if o.name in excluded:continue
  h.update(o.name.encode());h.update(json.dumps([list(r) for r in o.matrix_world]).encode());h.update(str(sorted((k,serial(v)) for k,v in o.items())).encode())
  if o.type=='MESH':
   coords=np.empty(len(o.data.vertices)*3,dtype=np.float32);o.data.vertices.foreach_get('co',coords);h.update(coords.tobytes())
   for f in o.data.polygons:h.update(str((tuple(f.vertices),f.material_index)).encode())
   for layer in o.data.uv_layers:
    uv=np.empty(len(layer.data)*2,dtype=np.float32);layer.data.foreach_get('uv',uv);h.update(uv.tobytes())
   h.update(str([m.name if m else None for m in o.data.materials]).encode())
 for name in sorted(old_material_names):
  m=bpy.data.materials[name];h.update(name.encode());h.update(str((tuple(m.diffuse_color),m.metallic,m.roughness,m.use_nodes)).encode())
  if m.use_nodes:
   for node in m.node_tree.nodes:
    h.update(str((node.name,node.type,[(i.name,serial(i.default_value)) for i in node.inputs if hasattr(i,'default_value')],node.image.name if node.type=='TEX_IMAGE' and node.image else None)).encode())
   h.update(str([(l.from_node.name,l.from_socket.name,l.to_node.name,l.to_socket.name) for l in m.node_tree.links]).encode())
 for image in sorted(bpy.data.images,key=lambda i:i.name):
  h.update(str((image.name,image.filepath,tuple(image.size),image.colorspace_settings.name)).encode())
  if image.packed_file:h.update(image.packed_file.data)
 h.update(str((s.render.engine,s.view_settings.view_transform,s.view_settings.look,s.view_settings.exposure,s.view_settings.gamma)).encode())
 h.update(str(sorted((k,serial(v)) for k,v in s.items() if not k.startswith('hb_fridge_'))).encode())
 return h.hexdigest()
before=appearance_snapshot();edge_report=[]
for i in range(2):
 sign=1 if i==0 else -1;door=doors[i]
 for name in ['reference_apartment_details_visual_'+str(41+4*i),'reference_apartment_details_visual_'+str(42+4*i)]:
  o=bpy.data.objects[name];T=door.matrix_world.inverted()@o.matrix_world;inv=T.inverted();moved=[]
  for v in o.data.vertices:
   point=T@v.co
   if sign*point.x>.2125:
    point.x+=sign*.008;v.co=inv@point;moved.append(v.index)
  expected=48 if name.endswith(str(41+4*i)) else 192;assert len(moved)==expected,(name,len(moved));o.data.update()
  edge_report.append(dict(name=name,moved_vertex_indices=moved,displacement_door_local=[sign*.008,0,0]))
for o in oldhandles:bpy.data.objects.remove(o,do_unlink=True)
material=bpy.data.materials[old_material_names.intersection({'reference_apartment_details_steel'}).pop()].copy();material.name='Fridge straight pull polished steel';material.roughness=.18;material.metallic=1
if material.use_nodes:
 shader=material.node_tree.nodes.get('Principled BSDF')
 if shader:shader.inputs['Roughness'].default_value=.18;shader.inputs['Metallic'].default_value=1

def cylinder_profile(axis,center,profile,sides=48):
 axis=Vector(axis).normalized();u=axis.cross(Vector((1,0,0)))
 if u.length<.1:u=axis.cross(Vector((0,1,0)))
 u.normalize();v=axis.cross(u).normalized();center=Vector(center);verts=[];faces=[]
 for position,radius in profile:
  for j in range(sides):
   angle=math.tau*j/sides;verts.append(tuple(center+axis*position+radius*(math.cos(angle)*u+math.sin(angle)*v)))
 for k in range(len(profile)-1):
  for j in range(sides):
   left=k*sides+j;right=k*sides+(j+1)%sides;faces.append((left,right,right+sides,left+sides))
 faces.extend([tuple(range(sides-1,-1,-1)),tuple((len(profile)-1)*sides+j for j in range(sides))]);return verts,faces

def add_part(verts,faces,axis,center,profile):
 vv,ff=cylinder_profile(axis,center,profile);offset=len(verts);verts.extend(vv);faces.extend(tuple(offset+j for j in f) for f in ff)

def mass_inertia(sign):
 # Original 750 g panel retained; handle uses 160 g hollow rail + two 10 g supports.
 # Central edge extends by 8 mm, with fixed panel mass and updated inertia.
 pieces=[(.75,np.array([sign*.2165,0,.955]),np.array([1.,0,0]),None,np.array([.433,.035,1.91]))]
 pieces.extend([(.16,np.array([sign*.35,-.095,.93]),np.array([0.,0,1]),.7,.014),(.01,np.array([sign*.35,-.05625,.68]),np.array([0.,1,0]),.0775,.011),(.01,np.array([sign*.35,-.05625,1.18]),np.array([0.,1,0]),.0775,.011)])
 mass=sum(row[0] for row in pieces);center=sum(m*c for m,c,_,_,_ in pieces)/mass;inertia=np.zeros((3,3))
 for m,c,axis,length,radius in pieces:
  if length is None:
   dx,dy,dz=radius;local=np.diag([dy*dy+dz*dz,dx*dx+dz*dz,dx*dx+dy*dy])*m/12
  else:
   axial=.5*m*radius*radius;cross=m*(3*radius*radius+length*length)/12;local=np.eye(3)*cross+np.outer(axis,axis)*(axial-cross)
  q=c-center;inertia+=local+m*(np.eye(3)*np.dot(q,q)-np.outer(q,q))
 values,vectors=np.linalg.eigh(inertia);assert min(values)>0
 if np.linalg.det(vectors)<0:vectors[:,0]*=-1
 return dict(mass=mass,ipos=center.tolist(),inertia=values.tolist(),iquat=list(Matrix(vectors.tolist()).to_quaternion()))
changes=[]
for i,door in enumerate(doors):
 sign=1 if i==0 else -1;x=sign*.35;verts=[];faces=[];radius=.014
 profile=[]
 for j in range(9):
  angle=-math.pi/2+j*math.pi/16;profile.append((-.336+radius*math.sin(angle),max(.00001,radius*math.cos(angle))))
 profile.append((.336,radius))
 for j in range(1,9):
  angle=j*math.pi/16;profile.append((.336+radius*math.sin(angle),max(.00001,radius*math.cos(angle))))
 add_part(verts,faces,(0,0,1),(x,-.095,.93),profile)
 for z in [.68,1.18]:
  add_part(verts,faces,(0,1,0),(x,0,z),[(-.095,.011),(-.027,.011),(-.024,.015),(-.0175,.015)])
  add_part(verts,faces,(0,1,0),(x,-.0205,z),[(-.003,.0175),(.003,.0175)])
 name=f'Fridge long straight pull {i}';mesh=bpy.data.meshes.new(name);mesh.from_pydata(verts,[],faces);mesh.update();o=bpy.data.objects.new(name,mesh);s.collection.objects.link(o);o.parent=door;o.matrix_parent_inverse=Matrix.Identity(4);o.location=(0,0,0);mesh.materials.append(material);o['hb_no_collision']=True
 for f in mesh.polygons:f.use_smooth=True
 excluded.add(o.name);seed=json.loads(door['hb_seed']);panel=[c for c in seed['collisions'] if c['name'].startswith('fridge_panel_')];assert len(panel)==1;panel[0]['pos'][0]=sign*.2165;panel[0]['size'][0]=.2165
 def collider(name,typ,pos,size,axis=(0,0,1)):
  return dict(name=name,type=typ,pos=pos,size=size,quat=list(Vector((0,0,1)).rotation_difference(Vector(axis))),rgba=[.5,.5,.5,1],friction=[1.1,.01,.0005])
 coll=[collider(f'fridge_door_{i}_straight_pull','capsule',[x,-.095,.93],[.014,.336,0])]
 for j,z in enumerate([.68,1.18]):
  coll.append(collider(f'fridge_door_{i}_straight_mount_{j}','cylinder',[x,-.05625,z],[.011,.03875,0],(0,1,0)))
  coll.append(collider(f'fridge_door_{i}_straight_collar_{j}','cylinder',[x,-.0205,z],[.0175,.003,0],(0,1,0)))
 seed.update(mass_inertia(sign));seed['collisions']=panel+coll;seed['sites'][0]['pos']=[x,-.095,.93]
 door['hb_seed']=json.dumps(seed);door['hb_collisions']=json.dumps(seed['collisions']);door['hb_sites']=json.dumps(seed['sites']);door['mass']=seed['mass'];door['hb_straight_pull_height_m']=.7
 if 'hb_curved_pull_height_m' in door:del door['hb_curved_pull_height_m']
 changes.append(dict(body=f'fridge_door_{i}',handle_name=name,handle_height_m=.7,bar_diameter_m=.028,bar_center_local=[x,-.095,.93],support_heights_m=[.68,1.18],new_panel_width_m=.433,mass_kg=seed['mass']))
assert appearance_snapshot()==before,'An unrelated object, existing material, texture or scene appearance changed'
s['hb_fridge_straight_revision']='20261117';bpy.ops.wm.save_as_mainfile(filepath=str(R/'source/blender_master/reference_apartment.blend'))
report=dict(original_gap_m=.020,target_gap_m=.004,edge_meshes=edge_report,unchanged_appearance_sha256=before,unrelated_appearance_unchanged=True,door_changes=changes,new_handle_material=material.name,inertia_basis='original .750 kg panel retained, .180 kg hollow metal pull engineering estimate, panel width updated with fixed outer edges')
a.report.write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='edge_meshes'},indent=2),flush=True)
