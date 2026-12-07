"""Regression: explicit USD triangles must retain the actual cabinet opening.

This reads saved USD and MJCF surfaces, without a renderer, stage mutation, or
contact-filter assumptions. It catches concave-n-gon fan filling of the mouth.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import mujoco
from pxr import Usd,UsdGeom

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/task_expansion_20261121'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--stages',nargs='+',default=['authored','native','dual_render'])
args=parser.parse_args()
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
meta=json.loads((ROOT/'scenes/office/task40_authoring.json').read_text())
source=digest(ROOT/'source/blender_master/office.blend')
assert source==meta['source_sha256']
goal=meta['goals']['O11']['drawer_extract']
m=mujoco.MjModel.from_xml_path(str(ROOT/'scenes/office/scene.xml'));d=mujoco.MjData(m);mujoco.mj_forward(m,d)
body=m.body(goal['fixture']).id;origin=d.xpos[body].copy();rotation=d.xmat[body].reshape(3,3)
geoms=[g for g in range(m.ngeom) if m.geom_bodyid[g]==body and m.geom_group[g]==1]
samples=[]
for x in [.0725,.3125,.5525]:
    for z in [.55,.58,.61,.64,.67,.70]:
        local=np.array([x,-.26,z]);start=origin+rotation@local;direction=rotation@np.array([0.,1.,0.])
        hits=[(mujoco.mj_rayMesh(m,d,g,start,direction),g) for g in geoms]
        distance,g=min((t,g) for t,g in hits if t>=0)
        assert distance>.47
        samples.append({'origin_fixture_local_m':local.tolist(),'origin_world_m':start.tolist(),'direction_world':direction.tolist(),'mujoco_first_distance_m':float(distance),'mujoco_first_geom':m.geom(g).name})

def intersect(triangles,start,direction):
    edge1=triangles[:,1]-triangles[:,0];edge2=triangles[:,2]-triangles[:,0]
    p=np.cross(np.broadcast_to(direction,edge2.shape),edge2);det=np.einsum('ij,ij->i',edge1,p)
    valid=np.abs(det)>1e-12;inv=np.zeros(len(det));inv[valid]=1/det[valid]
    relative=start-triangles[:,0];u=np.einsum('ij,ij->i',relative,p)*inv
    q=np.cross(relative,edge1);v=q@direction*inv;t=np.einsum('ij,ij->i',edge2,q)*inv
    valid&=(u>=-1e-8)&(v>=-1e-8)&(u+v<=1+1e-8)&(t>=0)
    return float(t[valid].min()) if valid.any() else None

stages=[]
for kind in args.stages:
    path=ROOT/f'isaac_assets/office/{kind}.usdc';stage=Usd.Stage.Open(str(path));cache=UsdGeom.XformCache()
    owner=stage.GetPrimAtPath('/World/Bodies/'+goal['fixture'])
    if not owner:
        owners=[p for p in stage.Traverse() if p.GetAttribute('userProperties:blender:object_name').Get()=='Printer credenza']
        assert len(owners)==1,(kind,[str(p.GetPath()) for p in owners]);owner=owners[0]
    surfaces=[];triangles=[];carcass=None
    for p in Usd.PrimRange(owner):
        if not p.IsA(UsdGeom.Mesh) or 'PhysicsColliders' in str(p.GetPath()):continue
        ancestor=p.GetParent();different_owner=False
        while ancestor and ancestor!=owner:
            if ancestor.HasAttribute('userProperties:hb_body_id'):
                different_owner=True;break
            ancestor=ancestor.GetParent()
        if different_owner:continue
        if UsdGeom.Imageable(p).ComputeVisibility()=='invisible':continue
        mesh=UsdGeom.Mesh(p);counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get(),int)
        # All exported visual faces are explicitly tessellated by Blender;
        # retaining an 8-gon would permit the exact visual defect under test.
        assert len(counts) and np.all(counts==3),(kind,str(p.GetPath()),np.unique(counts).tolist())
        pts=np.asarray(mesh.GetPointsAttr().Get(),float);xf=np.asarray(cache.GetLocalToWorldTransform(p),float)
        world=(np.c_[pts,np.ones(len(pts))]@xf)[:,:3]
        faces=np.asarray(mesh.GetFaceVertexIndicesAttr().Get(),int).reshape(-1,3)
        triangles.append(world[faces]);row={'path':str(p.GetPath()),'triangle_count':len(faces),'point_count':len(pts),'face_vertex_counts':[3]}
        surfaces.append(row)
        if 'Counter_carcass/' in str(p.GetPath()):carcass=row
    assert carcass and triangles,(kind,'missing actual cabinet mesh')
    triangles=np.concatenate(triangles)
    measured=[]
    for sample in samples:
        distance=intersect(triangles,np.array(sample['origin_world_m']),np.array(sample['direction_world']))
        assert distance is not None and distance>.47,(kind,sample,distance)
        error=abs(distance-sample['mujoco_first_distance_m'])
        assert error<2e-6,(kind,sample,distance,error)
        measured.append({**sample,'usd_first_distance_m':distance,'surface_distance_error_m':error})
    stages.append({'stage':kind,'file':str(path.relative_to(ROOT)),'sha256':digest(path),'status':'passed','actual_carcass_mesh':carcass,'visible_mesh_count':len(surfaces),'total_triangles':len(triangles),'actual_mesh_rays':measured,'maximum_surface_distance_error_m':max(r['surface_distance_error_m']for r in measured)})
report={'status':'passed','source_sha256':source,'scope':__doc__.strip(),'native_sha256':digest(ROOT/'isaac_assets/office/native.usdc'),'stages':stages,'mouth_rays_per_stage':len(samples),'first_hit_minimum_distance_m':min(r['usd_first_distance_m']for s in stages for r in s['actual_mesh_rays']),'false_front_at_world_x_059_absent':True,'fix':'Blender USD exporter triangulate_meshes=True: explicit Blender tessellation prevents renderer-dependent fan filling of the concave Boolean front face.'}
(OUT/'office_usd_cavity_parity.json').write_text(json.dumps(report,indent=2))
print(json.dumps({'status':'passed','source_sha256':source,'stages':[s['stage']for s in stages],'rays_per_stage':len(samples),'maximum_surface_error_m':max(s['maximum_surface_distance_error_m']for s in stages)}))
