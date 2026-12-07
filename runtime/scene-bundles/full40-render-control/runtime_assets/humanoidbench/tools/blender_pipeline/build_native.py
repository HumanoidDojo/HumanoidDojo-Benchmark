"""Create native PhysX from Blender-exported authoring manifest; no MuJoCo imports."""
from pathlib import Path
import json,sys,math,subprocess
from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,Gf,Sdf
R=Path(__file__).resolve().parents[2];key=sys.argv[1];folder=R/'isaac_assets'/key;data=json.loads((folder/'authoring_manifest.json').read_text())
Usd.Stage.Open(str(folder/'authored.usdc')).Flatten().Export(str(folder/'native.usdc'));s=Usd.Stage.Open(str(folder/'native.usdc'))
by_name={p.GetAttribute('userProperties:blender:object_name').Get():str(p.GetPath()) for p in s.Traverse() if p.HasAttribute('userProperties:hb_body_id')}
for b in data['bodies']:
 if b['blender_object'] not in by_name:
  path='/World/AuthoredBodies/'+b['id'];UsdGeom.Xform.Define(s,path).AddTransformOp().Set(Gf.Matrix4d(*sum(b['world_matrix'],[])).GetTranspose());by_name[b['blender_object']]=path
records={b['id']:b for b in data['bodies']};paths={b['id']:by_name[b['blender_object']] for b in data['bodies']};worlds={b['id']:Gf.Matrix4d(*sum(b['world_matrix'],[])).GetTranspose() for b in data['bodies']}
cache=UsdGeom.XformCache();child_world={b['id']:{c.GetName():cache.GetLocalToWorldTransform(c) for c in s.GetPrimAtPath(paths[b['id']]).GetChildren() if c.IsA(UsdGeom.Xformable)} for b in data['bodies']}
UsdGeom.Xform.Define(s,'/World/Bodies')
for b in sorted(data['bodies'],key=lambda b:paths[b['id']].count('/'),reverse=True):
 old=paths[b['id']];new='/World/Bodies/'+b['id'];edit=Sdf.BatchNamespaceEdit();edit.Add(old,new);assert s.GetRootLayer().Apply(edit);paths[b['id']]=new
active={}
def moving(bid):
 if bid is None:return False
 if bid not in active:active[bid]=bool(records[bid]['joints']) or moving(records[bid]['parent'])
 return active[bid]
items=[];ncoll=0;wheel_brakes=[]
v=lambda text:list(map(float,text.split()))
def qf(q):return Gf.Quatf(float(q.GetReal()),Gf.Vec3f(q.GetImaginary()))
for b in data['bodies']:
 path=paths[b['id']];prim=s.GetPrimAtPath(path);dynamic=moving(b['id']);world=worlds[b['id']]
 xf=UsdGeom.Xformable(prim);xf.ClearXformOpOrder();xf.AddTransformOp().Set(world);xf.SetResetXformStack(True)
 for child in prim.GetChildren():
  if child.GetName() in child_world[b['id']]:
   cx=UsdGeom.Xformable(child);cx.ClearXformOpOrder();cx.AddTransformOp().Set(child_world[b['id']][child.GetName()]*world.GetInverse())
 if dynamic:
  # Dynamic children (wheel axles) use independent world-space physics transforms.
  xf=UsdGeom.Xformable(prim);xf.ClearXformOpOrder();xf.AddTransformOp().Set(world);xf.SetResetXformStack(True)
  UsdPhysics.RigidBodyAPI.Apply(prim);mass=UsdPhysics.MassAPI.Apply(prim);inertial=b['inertial'] or {'mass':'.0001','pos':'0 0 0','diaginertia':'0.000001 0.000001 0.000001'};mass.CreateMassAttr(float(inertial['mass']));mass.CreateCenterOfMassAttr(Gf.Vec3f(*v(inertial['pos'])));mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*v(inertial['diaginertia'])))
  if inertial.get('quat'):
   q=v(inertial['quat']);mass.CreatePrincipalAxesAttr(Gf.Quatf(q[0],Gf.Vec3f(*q[1:])))
 for i,c in enumerate(b['collisions']):
  cp=path+'/PhysicsColliders/c'+str(i);typ=c['type'];size=v(c['size'])
  if typ=='mesh':
   geo=data['collision_meshes'][c['mesh']];shape=UsdGeom.Mesh.Define(s,cp);shape.CreatePointsAttr([Gf.Vec3f(*p) for p in geo['vertices']]);shape.CreateFaceVertexCountsAttr([3]*len(geo['faces']));shape.CreateFaceVertexIndicesAttr(sum(geo['faces'],[]));shape.CreateSubdivisionSchemeAttr('none');UsdPhysics.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr('convexHull');scale=None
  elif typ=='box':shape=UsdGeom.Cube.Define(s,cp);shape.CreateSizeAttr(2);scale=size
  elif typ=='sphere':shape=UsdGeom.Sphere.Define(s,cp);shape.CreateRadiusAttr(size[0]);scale=None
  elif typ=='ellipsoid':shape=UsdGeom.Sphere.Define(s,cp);shape.CreateRadiusAttr(1);scale=size
  elif typ in ['cylinder','capsule']:
   shape=(UsdGeom.Cylinder if typ=='cylinder' else UsdGeom.Capsule).Define(s,cp);shape.CreateRadiusAttr(size[0]);shape.CreateHeightAttr(size[1]*2);shape.CreateAxisAttr('Z');scale=None
  elif typ=='plane':shape=UsdGeom.Cube.Define(s,cp);shape.CreateSizeAttr(2);scale=[30,30,.01]
  else:raise ValueError(typ)
  xf=UsdGeom.Xformable(shape);xf.AddTranslateOp().Set(Gf.Vec3d(*v(c['pos'])));q=v(c.get('quat','1 0 0 0'));xf.AddOrientOp().Set(Gf.Quatf(q[0],Gf.Vec3f(*q[1:])))
  if scale:xf.AddScaleOp().Set(Gf.Vec3f(*scale))
  UsdGeom.Imageable(shape).CreateVisibilityAttr('invisible');UsdPhysics.CollisionAPI.Apply(shape.GetPrim());ncoll+=1
  friction=v(c.get('friction','.8 .015 .002'))[0];mp='/World/PhysicsMaterials/m'+str(round(friction*10000));material=UsdShade.Material.Define(s,mp);api=UsdPhysics.MaterialAPI.Apply(material.GetPrim());api.CreateStaticFrictionAttr(friction);api.CreateDynamicFrictionAttr(friction);api.CreateRestitutionAttr(0.);UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(material,materialPurpose='physics')
 joints=b['joints'] or ([{'name':b['id']+'_fixed','type':'fixed'}] if dynamic else [])
 for j in joints:
  if j['type']=='free':items.append({'id':b['id'],'kind':'object','path':path});continue
  jp='/World/Joints/'+j['name'];typ=j['type']
  if typ=='fixed':joint=UsdPhysics.FixedJoint.Define(s,jp)
  elif typ=='ball':joint=UsdPhysics.SphericalJoint.Define(s,jp)
  else:
   joint=(UsdPhysics.PrismaticJoint if typ=='slide' else UsdPhysics.RevoluteJoint).Define(s,jp);joint.CreateAxisAttr('X')
  axis=world.TransformDir(Gf.Vec3d(*v(j.get('axis','0 0 1')))).GetNormalized();frame=Gf.Rotation(Gf.Vec3d(1,0,0),axis).GetQuat();anchor=world.Transform(Gf.Vec3d(*v(j.get('pos','0 0 0'))))
  parent=b['parent'];pworld=worlds[parent] if parent and moving(parent) else Gf.Matrix4d(1)
  if parent and moving(parent):joint.CreateBody0Rel().SetTargets([paths[parent]])
  joint.CreateBody1Rel().SetTargets([path]);joint.CreateLocalPos0Attr(Gf.Vec3f(pworld.GetInverse().Transform(anchor)));joint.CreateLocalPos1Attr(Gf.Vec3f(world.GetInverse().Transform(anchor)));joint.CreateLocalRot0Attr(qf(pworld.ExtractRotationQuat().GetInverse()*frame));joint.CreateLocalRot1Attr(qf(world.ExtractRotationQuat().GetInverse()*frame));joint.CreateCollisionEnabledAttr(False)
  if typ in ['ball','fixed']:continue
  limits=v(j.get('range','-180 180'))
  if 'wheel' in b['id']:
   # MuJoCo frictionloss is a maximum resisting joint torque (N m).
   # PhysxJointAPI.jointFriction is a dimensionless articulation-only
   # coefficient, so it cannot preserve that authored quantity. A passive
   # zero-velocity angular drive supplies a smooth, torque-capped analogue
   # for these independently constrained caster hinges instead.
   torque=max(0.,float(j.get('frictionloss',0))) if typ=='hinge' else 0.
   if torque:
    drive=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),'angular')
    drive.CreateTypeAttr('force');drive.CreateStiffnessAttr(0.)
    drive.CreateTargetVelocityAttr(0.);drive.CreateDampingAttr(1.)
    drive.CreateMaxForceAttr(torque)
    wheel_brakes.append({'body':b['id'],'joint':jp,
                         'source_frictionloss_nm':torque,'max_torque_nm':torque})
   continue
  joint.CreateLowerLimitAttr(limits[0]);joint.CreateUpperLimitAttr(limits[1])
  drive_kind='linear' if typ=='slide' else 'angular';drive=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),drive_kind);drive.CreateTypeAttr('force');drive.CreateStiffnessAttr(float(j.get('stiffness',0)) if typ=='slide' else 90);drive.CreateDampingAttr(float(j.get('damping',0)) if typ=='slide' else 25);drive.CreateMaxForceAttr(100);drive.CreateTargetPositionAttr(0)
  if 'wheel' not in b['id']:items.append({'id':b['id'],'kind':'door','path':path,'joint':jp,'drive':drive_kind,'limits':limits})
# MuJoCo welds fixed descendants into a single collision body. PhysX uses
# fixed constraints here, so explicitly suppress internal welded-assembly contact.
def weld_root(bid):
 b=records[bid]
 return bid if b['joints'] or not b['parent'] else weld_root(b['parent'])
welds={}
for bid in records:
 if moving(bid):welds.setdefault(weld_root(bid),[]).append(bid)
for members in welds.values():
 for i,a in enumerate(members):
  targets=[paths[b] for b in members[i+1:]]
  if targets:UsdPhysics.FilteredPairsAPI.Apply(s.GetPrimAtPath(paths[a])).CreateFilteredPairsRel().SetTargets(targets)
for a,b in data.get('contact_exclusions',[]):
 if not moving(a) and moving(b):a,b=b,a
 # PhysX filters need collider or rigid-body targets, not untyped static Xforms.
 owners=[paths[a]] if moving(a) else [paths[a]+'/PhysicsColliders/c'+str(i) for i in range(len(records[a]['collisions']))]
 targets=[paths[b]] if moving(b) else [paths[b]+'/PhysicsColliders/c'+str(i) for i in range(len(records[b]['collisions']))]
 for owner_path in owners:
  api=UsdPhysics.FilteredPairsAPI.Apply(s.GetPrimAtPath(owner_path));rel=api.CreateFilteredPairsRel();rel.SetTargets(list(rel.GetTargets())+targets)
scene=UsdPhysics.Scene.Define(s,'/World/PhysicsScene');scene.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));scene.CreateGravityMagnitudeAttr(9.81)
x,y=data['size'][:2];c=UsdGeom.Camera.Define(s,'/World/Camera');c.CreateFocalLengthAttr(35);c.CreateHorizontalApertureAttr(36);c.CreateVerticalApertureAttr(27);c.CreateClippingRangeAttr(Gf.Vec2f(.05,200));target=Gf.Vec3d(x/2,y/2,.4);c.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(target+Gf.Vec3d(2,-max(x,y)*.55,max(x,y)*1.9),target,Gf.Vec3d(0,0,1)).GetInverse())
s.GetRootLayer().Save()
(folder/'native_interactions.json').write_text(json.dumps({'scene':key,'size':data['size'],'rigid_paths':[paths[b['id']] for b in data['bodies'] if moving(b['id'])],'items':items,'source_unmatched':[],'mesh_colliders':ncoll,'source_blend':data['source_blend'],'source_sha256':data['source_sha256'],'physics':'Blender-authored common collision/joint definitions -> independent PhysX and MuJoCo','wheel_friction_approximation':{'model':'torque_limited_zero_velocity_angular_drive','description':'Wheel hinge frictionloss is approximated by a passive angular drive with zero stiffness and velocity target, damping 1 N m/(degree/s), and maximum torque equal to the authored MuJoCo frictionloss. This is a smooth bounded-friction approximation, not the dimensionless articulation-only PhysX jointFriction coefficient.','schema_documentation':'PhysxSchema/resources/schema.usda#PhysxJointAPI.jointFriction (recommends zero-stiffness, zero-velocity-target drives for dynamic joint friction)','drive_type':'force','stiffness':0.,'target_velocity_deg_s':0.,'damping_nm_per_deg_s':1.,'joints':wheel_brakes}},indent=2))
subprocess.run([sys.executable,str(R/'tools/restore_native_looks.py'),key],check=True)
print('NATIVE_FROM_BLENDER',key,len(items),'items',ncoll,'colliders')
