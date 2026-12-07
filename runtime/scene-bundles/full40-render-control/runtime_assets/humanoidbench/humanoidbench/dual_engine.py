"""Single-authority MuJoCo physics with a render-only USD state mirror.
Inspired by SIMPLE's physics/render split; implemented for our Blender masters.
Import after SimulationApp when used inside Isaac Sim (pxr must come from Kit).
"""
import json,hashlib
from pathlib import Path
import numpy as np
import mujoco
from pxr import UsdGeom,UsdPhysics,Gf,Vt
from .env import ROOT,SceneEnv

class DualEngine:
    def __init__(self,scene,stage,*,robot=False,task=None,render_hz=30):
        if render_hz<=0:raise ValueError('render_hz must be positive')
        self.env=SceneEnv(scene,robot=robot,task=task);self.stage=stage
        self.render_hz=render_hz;self.remainder=0.;self.frame_id=0;self.controller=None
        meta=json.loads((ROOT/'isaac_assets'/scene/'dual_render.json').read_text())
        for path,expected in [(Path(meta['source_blend']),meta['source_sha256']),(ROOT/'isaac_assets'/scene/'native.usdc',meta['native_sha256']),(self.env.xml_path,meta['mjcf_sha256'][self.env.xml_path.name])]:
            if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError(f'Stale render export: {path}; run tools/build_dual_render.py {scene}')
        for p in stage.Traverse():
            if p.IsA(UsdPhysics.Scene) or p.IsA(UsdPhysics.Joint) or p.HasAPI(UsdPhysics.RigidBodyAPI) or p.HasAPI(UsdPhysics.CollisionAPI):raise ValueError(f'Physics schema in render-only stage: {p.GetPath()}')
        self.entries=[]
        for row in meta['mappings']:
            if row['robot'] and not robot:continue
            b=self.env.model.body(row['body']).id;p=stage.GetPrimAtPath(row['path'])
            if not p:raise ValueError(f'Missing render body {row["path"]}')
            self.entries.append((b,UsdGeom.Xformable(p).GetOrderedXformOps()[0],Gf.Matrix4d(*sum(row['offset'],[]))))
        UsdGeom.Imageable(stage.GetPrimAtPath('/World/Robot')).GetVisibilityAttr().Set('inherited' if robot else 'invisible')
        from .deformable import Skinner
        self.skins=[]
        for row in meta.get('skins',[]):
            sk=self.env.model.skin(row['skin']).id;mesh=UsdGeom.Mesh(stage.GetPrimAtPath(row['path']));self.skins.append((Skinner(self.env.model,sk),mesh,self.env.model.body(row['owner']).id))
        self._layout_hidden=set()
        self.ink=[UsdGeom.Imageable(stage.GetPrimAtPath('/World/Bodies/'+self.env.model.body(b).name)) for b in self.env.whiteboard.marks]
        self.sync()

    def sync(self):
        m,d=self.env.model,self.env.data
        # mj_step leaves xpos at the pre-integration state; refresh once at frame boundary.
        mujoco.mj_forward(m,d)
        for b,op,offset in self.entries:
            q=d.xquat[b];pose=Gf.Matrix4d().SetRotate(Gf.Quatd(float(q[0]),Gf.Vec3d(*map(float,q[1:])))).SetTranslateOnly(Gf.Vec3d(*map(float,d.xpos[b])))
            op.Set(offset*pose)
        deleted=self.env.layout_deleted
        for b in deleted|self._layout_hidden:
            prim=self.stage.GetPrimAtPath('/World/Bodies/'+m.body(b).name)
            if prim:UsdGeom.Imageable(prim).GetVisibilityAttr().Set('invisible' if b in deleted else 'inherited')
        self._layout_hidden=set(deleted)
        for body,imageable,erased in zip(self.env.whiteboard.marks,self.ink,self.env.whiteboard.erased):imageable.GetVisibilityAttr().Set('invisible' if erased or body in deleted else 'inherited')
        for skinner,mesh,owner in self.skins:
            points=skinner.vertices(d)
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
            mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(skinner.normals(points).astype(np.float32)))
            mesh.GetVisibilityAttr().Set('invisible' if owner in deleted else 'inherited')
        self.synced_time=float(d.time)
        return {'frame_id':self.frame_id,'sim_time':self.synced_time}

    def step(self,action=None):
        self.remainder+=1/self.render_hz
        n=int((self.remainder+1e-12)/self.env.model.opt.timestep)
        self.remainder-=n*self.env.model.opt.timestep
        if n:
            if self.controller:
                if action is not None:raise ValueError('Use controller targets rather than raw torque actions in WBC mode')
                self.controller.step(n)
            else:self.env.step(action,nstep=n)
        self.frame_id+=1
        return self.sync()

    def reset(self):
        self.env.reset();self.remainder=0.;self.frame_id=0
        if self.controller:self.controller.reset(initialize_pose=True);self.controller.set_velocity()
        return self.sync()

    def enable_wbc(self):
        from .controllers.groot_wbc import GrootWBC
        self.controller=GrootWBC(self.env);self.controller.reset(initialize_pose=True);self.sync()
        return self.controller

    def pose_error(self):
        cache=UsdGeom.XformCache();m,d=self.env.model,self.env.data;pe=0.;re=0.
        for b,op,offset in self.entries:
            actual=offset.GetInverse()*cache.GetLocalToWorldTransform(op.GetAttr().GetPrim());p=np.array(actual.ExtractTranslation());q=actual.ExtractRotationQuat();q=np.array([q.GetReal(),*q.GetImaginary()]);q/=np.linalg.norm(q)
            pe=max(pe,float(np.linalg.norm(p-d.xpos[b])));re=max(re,float(2*np.arccos(np.clip(abs(q@d.xquat[b]),0,1))))
        de=max((float(np.max(np.linalg.norm(np.asarray(mesh.GetPointsAttr().Get())-skinner.vertices(d),axis=1))) for skinner,mesh,owner in self.skins),default=0.)
        return {'deformed_vertices_m':de,'position_m':pe,'rotation_rad':re,'mapped_bodies':len(self.entries)}

    def close(self):self.env.close()
