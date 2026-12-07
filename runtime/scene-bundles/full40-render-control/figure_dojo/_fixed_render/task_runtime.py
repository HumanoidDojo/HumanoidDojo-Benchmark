import os
"""Apply the same recorded-state and exo-camera rules as the current 40-video batch.
No physics stepping. Environment geometry comes from the shared root scene.
"""
from pathlib import Path
import json
import numpy as np
from pxr import UsdGeom,Gf
REPLAY=Path(os.environ.get('HUMANOIDDOJO_REPLAY_DIR', str(Path(__file__).resolve().parent / 'replay')))
REPORTS=REPLAY.parent.parent/'outputs/exo_40_pathtracing4_20261127/reports'

def pose(p,q):
    return Gf.Matrix4d().SetRotate(Gf.Quatd(float(q[0]),Gf.Vec3d(*map(float,q[1:])))).SetTranslateOnly(Gf.Vec3d(*map(float,p)))

def task_profile(task,scene):
    from profile_runtime import load_profile
    file=REPORTS/f'{task}_render.json'
    if file.exists():
        report=json.loads(file.read_text())
        if report.get('capture_spp_min')==4:
            profile=report['profile']
            current=load_profile(scene)
            # Preserve the recorded camera/output layout, but use the saved
            # scene exposure and AO rather than historical render values.
            for key in ('/rtx/post/tonemap/filmIso','/rtx/ambientOcclusion/enabled'):
                profile['settings'][key]=current['settings'][key]
            for key in ('omni:rtx:post:tonemap:filmIso','omni:rtx:ambientOcclusion:enabled'):
                profile['render_product_attributes'][key]=current['render_product_attributes'][key]
            return profile
    profile=load_profile(scene)
    profile['resolution']=[1600,900]
    profile['lens']['verticalAperture']=20.25
    profile['settings']['/rtx/pathtracing/spp']=4
    profile['settings']['/rtx/pathtracing/totalSpp']=4
    profile['render_product_attributes']['omni:rtx:pt:samplesPerIteration']=4
    profile['render_product_attributes']['omni:rtx:pt:samplesPerPixel']=4
    return profile

class RecordedTask:
    def __init__(self,stage,task):
        self.stage=stage;self.task=task
        # The archived R06 grasp uses a taller R07 basket handle. Keep the
        # geometry profile paired with its states even after rebuilding entries.
        basket_profile=stage.GetPrimAtPath('/World').GetVariantSets().GetVariantSet('BasketHandleProfile')
        if basket_profile:
            basket_profile.SetVariantSelection('R06Tall' if task.upper()=='R06' else 'Standard')
        self.state=np.load(REPLAY/f'{task}.npz')
        self.camera=np.load(REPLAY/f'{task}_camera.npz')
        names=list(self.state['body_names']);self.bound=[];self.vis=[]
        for row in json.loads((REPLAY/f'{task}_bindings.json').read_text()):
            b=names.index(row['body']);prim=stage.GetPrimAtPath(row['path'])
            if not prim:raise RuntimeError(f"Missing recorded body: {row['path']}")
            x=UsdGeom.Xformable(prim);x.ClearXformOpOrder();x.SetResetXformStack(True)
            op=x.AddTransformOp(opSuffix='replay')
            off=Gf.Matrix4d(*np.asarray(row['offset']).ravel().tolist())
            self.bound.append((b,op,off))
            if np.any(self.state['hidden'][:,b]):self.vis.append((b,UsdGeom.Imageable(prim).GetVisibilityAttr()))
        self.whiteboard=[]
        for k,n in enumerate(self.state['whiteboard_body_names']):
            p=stage.GetPrimAtPath('/World/Bodies/'+str(n))
            if p:self.whiteboard.append((k,UsdGeom.Imageable(p).GetVisibilityAttr()))
        self.camera_prim=UsdGeom.Camera(stage.GetPrimAtPath('/World/ExoFollow'))
        if not self.camera_prim:raise RuntimeError('Task exo camera missing')
        cfg=json.loads((REPLAY/'cameras.json').read_text())[task]
        self.camera_prim.GetFocalLengthAttr().Set(16. if task=='H07' else cfg.get('focal_length_mm',20.))
        x=UsdGeom.Xformable(self.camera_prim);x.ClearXformOpOrder();self.camera_op=x.AddTransformOp()
        self.frame_count=len(self.state['positions'])
    def apply(self,frame=0):
        i=int(frame)
        if not 0<=i<self.frame_count:raise ValueError(f'Frame must be 0..{self.frame_count-1}')
        for b,op,off in self.bound:op.Set(off*pose(self.state['positions'][i,b],self.state['rotations'][i,b]))
        for b,attr in self.vis:attr.Set('invisible' if self.state['hidden'][i,b] else 'inherited')
        for k,attr in self.whiteboard:attr.Set('invisible' if self.state['whiteboard_erased'][i,k] else 'inherited')
        view=Gf.Matrix4d().SetLookAt(Gf.Vec3d(*self.camera['eyes'][i]),Gf.Vec3d(*self.camera['targets'][i]),Gf.Vec3d(0,0,1))
        self.camera_op.Set(view.GetInverse())
        return {'task':self.task,'frame':i,'source_index':int(self.state['source_indices'][i]),'frames':self.frame_count}
