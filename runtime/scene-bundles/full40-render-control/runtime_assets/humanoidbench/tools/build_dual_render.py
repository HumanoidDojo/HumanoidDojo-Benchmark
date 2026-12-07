"""Build an Isaac render-only stage from the canonical Blender visual export.
MuJoCo supplies all body poses, including rigid descendants and G1/Dex3 links.
No PhysX scene, collider, articulation or joint is retained.
"""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from pxr import Usd,UsdGeom,UsdShade,UsdPhysics,Gf,Sdf,Tf,Vt
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.env import SceneEnv,SCENES

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def build(key):
 folder=R/'isaac_assets'/key;source=folder/'native.usdc';target=folder/'dual_render.usdc'
 Usd.Stage.Open(str(source)).Flatten().Export(str(target));s=Usd.Stage.Open(str(target))
 for p in reversed(list(s.Traverse())):
  if p.IsA(UsdPhysics.Joint) or p.IsA(UsdPhysics.Scene) or p.GetName()=='PhysicsColliders':s.RemovePrim(p.GetPath())
 for p in s.Traverse():
  p.SetMetadata('apiSchemas',Sdf.TokenListOp.CreateExplicit([a for a in p.GetAppliedSchemas() if not ('Physics' in a or 'Physx' in a)]))
  for name in list(p.GetPropertyNames()):
   if name.startswith(('physics:','physx')):p.RemoveProperty(name)
 with SceneEnv(key,robot=True) as e:
  m,d=e.model,e.data
  UsdGeom.Xform.Define(s,'/World/Robot')
  for b in range(1,m.nbody):
   name=m.body(b).name
   if not name.startswith('g1_'):continue
   body=UsdGeom.Xform.Define(s,'/World/Robot/'+name);body.SetResetXformStack(True)
   for g in range(m.ngeom):
    if m.geom_bodyid[g]!=b or m.geom_group[g]!=1:continue
    if m.geom_type[g]!=7:raise ValueError('Unexpected robot visual primitive')
    mid=int(m.geom_dataid[g]);a=m.mesh_vertadr[mid];n=m.mesh_vertnum[mid];f=m.mesh_faceadr[mid];nf=m.mesh_facenum[mid]
    path=str(body.GetPath())+'/visual_'+str(g);mesh=UsdGeom.Mesh.Define(s,path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(m.mesh_vert[a:a+n].copy()));mesh.CreateFaceVertexCountsAttr([3]*nf);mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(m.mesh_face[f:f+nf].flatten().copy()));mesh.CreateSubdivisionSchemeAttr('none')
    q=m.geom_quat[g];UsdGeom.Xformable(mesh).AddTransformOp().Set(Gf.Matrix4d().SetRotate(Gf.Quatd(float(q[0]),Gf.Vec3d(*map(float,q[1:])))).SetTranslateOnly(Gf.Vec3d(*map(float,m.geom_pos[g]))))
    rgba=m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g]>=0 else m.geom_rgba[g]
    mat=UsdShade.Material.Define(s,path+'/Material');shader=UsdShade.Shader.Define(s,path+'/Material/Surface');shader.CreateIdAttr('UsdPreviewSurface');shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float,rgba[:3])));shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.4);mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface');UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
  mappings=[];missing=[];cache=UsdGeom.XformCache()
  for b in range(1,m.nbody):
   name=m.body(b).name;path=('/World/Robot/' if name.startswith('g1_') else '/World/Bodies/')+name;prim=s.GetPrimAtPath(path)
   if not prim:
    if name.startswith('H_doll_floor_volume_'):continue
    missing.append(name);continue
   q=d.xquat[b];rest=Gf.Matrix4d().SetRotate(Gf.Quatd(float(q[0]),Gf.Vec3d(*map(float,q[1:])))).SetTranslateOnly(Gf.Vec3d(*map(float,d.xpos[b])))
   offset=Gf.Matrix4d(1) if name.startswith('g1_') else cache.GetLocalToWorldTransform(prim)*rest.GetInverse()
   xf=UsdGeom.Xformable(prim);xf.ClearXformOpOrder();xf.SetResetXformStack(True);xf.AddTransformOp().Set(offset*rest)
   mappings.append({'body':name,'path':path,'offset':[list(r) for r in offset],'robot':name.startswith('g1_')})
  if missing:raise ValueError(f'Unmapped MuJoCo bodies: {missing}')
  skins=[]
  from humanoidbench.deformable import Skinner
  for sk in range(m.nskin):
   path='/World/Deformables/'+m.skin(sk).name;mesh=UsdGeom.Mesh.Define(s,path);vertices=Skinner(m,sk).vertices(d)
   mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices.astype(np.float32)));fa=m.skin_faceadr[sk];nf=m.skin_facenum[sk];mesh.CreateFaceVertexCountsAttr([3]*nf);mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(m.skin_face[fa:fa+nf].ravel().copy()));mesh.CreateSubdivisionSchemeAttr('none');mesh.CreateDoubleSidedAttr(True);mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(Skinner(m,sk).normals(vertices).astype(np.float32)));mesh.SetNormalsInterpolation('vertex')
   color=m.skin_rgba[sk,:3];linear=np.where(color<=.04045,color/12.92,((color+.055)/1.055)**2.4)
   mat=UsdShade.Material.Define(s,path+'/Material');sh=UsdShade.Shader.Define(s,path+'/Material/Surface');sh.CreateIdAttr('UsdPreviewSurface');sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float,linear)));sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.95);mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface');UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
   skins.append({'skin':m.skin(sk).name,'path':path,'owner':'H_doll_floor'})
  if skins:
   for row in mappings:
    if row['body'].startswith('H_doll_floor'):UsdGeom.Imageable(s.GetPrimAtPath(row['path'])).MakeInvisible()
  s.GetRootLayer().Save()
 report={'scene':key,'physics':'MuJoCo only','render':'Isaac RTX only','source_blend':str(R/'source/blender_master'/f'{key}.blend'),'source_sha256':digest(R/'source/blender_master'/f'{key}.blend'),'native_sha256':digest(source),'mjcf_sha256':{n:digest(R/'scenes'/key/n) for n in ['scene.xml','scene_g1.xml']},'mappings':mappings,'skins':skins}
 (folder/'dual_render.json').write_text(json.dumps(report,indent=2));print('DUAL_RENDER_BUILT',key,len(mappings),flush=True)
if __name__=='__main__':
 for key in SCENES if sys.argv[1]=='all' else [sys.argv[1]]:build(key)
