"""Author long curved residential pulls and align the short retail pull.
Saved Blender masters are the source; rebuild both engines after this script.
"""
import argparse,hashlib,json,math
from pathlib import Path
import bpy,bmesh,numpy as np
from mathutils import Vector,Matrix,Quaternion
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]);p.add_argument('--report',type=Path,required=True);a=p.parse_args();R=a.root;report={}
def load(scene):
 bpy.ops.wm.open_mainfile(filepath=str(R/'source/blender_master'/f'{scene}.blend'),load_ui=False,use_scripts=False)
 return bpy.context.scene

def fingerprint(excluded):
 h=hashlib.sha256()
 for o in sorted(bpy.context.scene.objects,key=lambda o:o.name):
  if o.name in excluded:continue
  h.update(o.name.encode());h.update(str(tuple(tuple(r) for r in o.matrix_world)).encode());h.update(str(sorted((k,str(v)) for k,v in o.items())).encode())
  if o.type=='MESH':
   for v in o.data.vertices:h.update(str(tuple(v.co)).encode())
   for f in o.data.polygons:h.update(str((tuple(f.vertices),f.material_index)).encode())
   h.update(str([m.name if m else '' for m in o.data.materials]).encode())
 return h.hexdigest()

def tube(points,radius):
 vertices=[];faces=[];sides=24
 for i,point in enumerate(points):
  tangent=(points[min(i+1,len(points)-1)]-points[max(i-1,0)]).normalized();u=Vector((1,0,0));v=tangent.cross(u).normalized()
  for j in range(sides):
   angle=math.tau*j/sides;vertices.append(tuple(point+radius*(math.cos(angle)*u+math.sin(angle)*v)))
 for i in range(len(points)-1):
  for j in range(sides):
   x=i*sides+j;y=i*sides+(j+1)%sides;faces.append((x,y,y+sides,x+sides))
 faces.extend([tuple(range(sides-1,-1,-1)),tuple((len(points)-1)*sides+j for j in range(sides))])
 return vertices,faces

def update_inertia(seed,x,points):
 # The original .795 kg assembly contains a .750 kg panel and .045 kg pull.
 # New hollow rail: .160 kg; mounting feet: .010 kg each (engineering estimate).
 old=[(.035,np.array([x,-.095,.93]),np.array([0.,0,1]),.15,.014),(.005,np.array([x,-.06,.855]),np.array([0.,1,0]),.07,.009),(.005,np.array([x,-.06,1.005]),np.array([0.,1,0]),.07,.009)]
 lengths=[(q-p).length for p,q in zip(points[:-1],points[1:])];total_length=sum(lengths)
 new=[(.16*l/total_length,np.array((p+q)/2),np.array((q-p).normalized()),l,.014) for p,q,l in zip(points[:-1],points[1:],lengths)]
 new.extend((.01,np.array([x,-.02675,z]),np.array([0.,1,0]),.0185,.018) for z in [.598,1.262])
 def shift(m,c):return m*(np.eye(3)*np.dot(c,c)-np.outer(c,c))
 def rod(m,axis,length,radius):
  axial=.5*m*radius**2;cross=m*(3*radius**2+length**2)/12
  return np.eye(3)*cross+np.outer(axis,axis)*(axial-cross)
 mass=seed['mass'];center=np.array(seed['ipos']);rot=np.array(Quaternion(seed['iquat']).to_matrix());first=mass*center;inertia=rot@np.diag(seed['inertia'])@rot.T+shift(mass,center)
 for sign,items in [(-1,old),(1,new)]:
  for m,c,axis,length,radius in items:
   mass+=sign*m;first+=sign*m*c;inertia+=sign*(rod(m,axis,length,radius)+shift(m,c))
 center=first/mass;values,vectors=np.linalg.eigh(inertia-shift(mass,center));assert min(values)>0
 if np.linalg.det(vectors)<0:vectors[:,0]*=-1
 seed.update(mass=mass,ipos=center.tolist(),inertia=values.tolist(),iquat=list(Matrix(vectors.tolist()).to_quaternion()))
 return dict(old_door_mass_kg=.795,new_door_mass_kg=mass,old_handle_mass_kg=.045,new_handle_mass_kg=.18,basis='engineering estimate for hollow metal rail; source panel retained')

s=load('reference_apartment');assert s.get('hb_fridge_handle_revision')!='20261117','Already applied'
doors=[bpy.data.objects['HB_fridge_door_'+str(i)] for i in range(2)];old=[bpy.data.objects['reference_apartment_details_visual_'+str(41+4*i)] for i in range(2)];excluded={o.name for o in doors+old};before=fingerprint(excluded);changes=[]
for i,(door,obj) in enumerate(zip(doors,old)):
 transform=door.matrix_world.inverted()@obj.matrix_world;bm=bmesh.new();bm.from_mesh(obj.data);remove=[v for v in bm.verts if (transform@v.co).y<-.024];assert len(remove)==768
 bmesh.ops.delete(bm,geom=remove,context='VERTS');bm.to_mesh(obj.data);bm.free();assert len(obj.data.vertices)==96
 x=.35 if i==0 else -.35;points=[Vector((x,-.035-.075*math.sin(math.pi*j/64)**2,.598+.664*j/64)) for j in range(65)];vertices,faces=tube(points,.014)
 for z in [.598,1.262]:
  v,f=tube([Vector((x,-.0175,z)),Vector((x,-.036,z))],.018);offset=len(vertices);vertices.extend(v);faces.extend(tuple(offset+k for k in face) for face in f)
 name=f'Fridge long curved pull {i}';mesh=bpy.data.meshes.new(name);mesh.from_pydata(vertices,[],faces);mesh.update();new=bpy.data.objects.new(name,mesh);s.collection.objects.link(new);new.parent=door;new.matrix_parent_inverse=Matrix.Identity(4);new.location=(0,0,0);new.data.materials.append(obj.data.materials[0]);new['hb_no_collision']=True
 for f in mesh.polygons:f.use_smooth=True
 excluded.add(name);seed=json.loads(door['hb_seed']);panel=[c for c in seed['collisions'] if c['name'].startswith('fridge_panel_')];assert len(panel)==1
 collisions=[];sample=points[::2]
 for j,(start,end) in enumerate(zip(sample[:-1],sample[1:])):
  collisions.append(dict(name=f'fridge_door_{i}_curved_pull_{j:02d}',type='capsule',pos=list((start+end)/2),quat=list(Vector((0,0,1)).rotation_difference((end-start).normalized())),size=[.014,(end-start).length/2,0],rgba=[.5,.5,.5,1],friction=[1.1,.01,.0005]))
 for j,z in enumerate([.598,1.262]):
  collisions.append(dict(name=f'fridge_door_{i}_pull_mount_{j}',type='cylinder',pos=[x,-.02675,z],quat=list(Vector((0,0,1)).rotation_difference(Vector((0,1,0)))),size=[.018,.00925,0],rgba=[.5,.5,.5,1],friction=[1.1,.01,.0005]))
 mass=update_inertia(seed,x,sample);seed['collisions']=panel+collisions;seed['sites'][0]['pos']=[x,-.11,.93]
 door['hb_seed']=json.dumps(seed);door['hb_collisions']=json.dumps(seed['collisions']);door['hb_sites']=json.dumps(seed['sites']);door['mass']=seed['mass'];door['hb_curved_pull_height_m']=.7
 changes.append(dict(body=f'fridge_door_{i}',height_m=.7,tube_diameter_m=.028,collision_segments=32,max_front_projection_m=.124,mass=mass))
assert fingerprint(excluded)==before,'Unrelated apartment object changed'
s['hb_fridge_handle_revision']='20261117';report['reference_apartment']=dict(changes=changes,unrelated_objects_sha256=before,unrelated_objects_unchanged=True);bpy.ops.wm.save_as_mainfile(filepath=str(R/'source/blender_master/reference_apartment.blend'))
s=load('retail');short=bpy.data.objects['Vertical pull'];long=bpy.data.objects['Vertical pull.001'];assert abs(short.dimensions.z-.32)<1e-5 and abs(long.dimensions.z-.57)<1e-5
excluded={short.name,short.parent.name};before=fingerprint(excluded);old_height=float(short.dimensions.z);short.data=long.data.copy();short.parent['grasp']=(.86,-.07,.955);bpy.context.view_layer.update();assert abs(short.dimensions.z-.57)<1e-5
assert fingerprint(excluded)==before,'Unrelated retail object changed'
s['hb_fridge_handle_revision']='20261117';report['retail']=dict(body=short.parent.get('task_instance',short.parent.name),old_height_m=old_height,new_height_m=float(short.dimensions.z),matches=['Vertical pull.001','Vertical pull.002'],mesh_coordinates_identical=[v.co[:] for v in short.data.vertices]==[v.co[:] for v in long.data.vertices],unrelated_objects_sha256=before,unrelated_objects_unchanged=True)
bpy.ops.wm.save_as_mainfile(filepath=str(R/'source/blender_master/retail.blend'));a.report.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
