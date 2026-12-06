"""Headless Figure Dojo observations synchronized to real MuJoCo state.

No recorded trajectory player, HTTP interface, preview or image/video writer.
Isaac is a renderer only; all physical integration remains in MuJoCo.
"""
from __future__ import annotations
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
from queue import Queue
import sys
from threading import Thread
import time
import traceback
import uuid


ROOT=Path('@WORKSPACE@/runtime/xr1-741/active')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--socket',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--recording-only',action='store_true');parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--physics-gpu',type=int,help='CUDA ordinal of the selected physical renderer GPU')
    parser.add_argument('--batch-dir',type=Path,default=ROOT/'runtime/guobench/evalue/office_8')
    parser.add_argument('--assets-manifest',type=Path,default=ROOT/'assets-manifest.json')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(args.batch_dir))
    from render_server import Handler,Server
    from isaac_bridge import MODEL_FIELDS,DATA_FIELDS
    os.environ['OMNI_KIT_ACCEPT_EULA']='YES'
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':True,'renderer':'PathTracing','width':640,'height':480,'multi_gpu':False,'active_gpu':args.gpu,
        'physics_gpu':args.gpu if args.physics_gpu is None else args.physics_gpu,
        'extra_args':['--/app/useFabricSceneDelegate=false','--/log/file='+str(args.output/'kit.log'),
            '--/app/userConfigPath='+str(args.output/'user.config.json'),'--/app/tokens/cache='+str(ROOT/'cache/isaac'),
            '--/app/tokens/data='+str(ROOT/'cache/isaac-data'),'--/app/tokens/logs='+str(args.output),
            '--/privacy/consent/enableAnonymousData=false','--/telemetry/enableAnonymousData=false']})
    import carb
    import mujoco as mj
    import numpy as np
    import omni.usd
    import omni.timeline
    import omni.replicator.core as rep
    from pxr import Gf,UsdGeom,UsdLux
    assert mj.__version__=='3.3.1'
    report=dict(renderer='Isaac Sim 5.1 Figure Dojo',frames=0,physics_steps=0,physx_steps=0,
                recording=False,preview=False,visualization=False,status='starting')
    contexts={};stage=None;stage_task=None;bindings=[];camera=None;camera_op=None;product=None;annotator=None;warmup_pending=True
    assets=json.loads(args.assets_manifest.read_text())['tasks']
    figure=ROOT/'figure_dojo'
    folders={'H':'公寓_IsaacSim_USD','O':'办公室_IsaacSim_USD','R':'超市_IsaacSim_USD'}
    scene_names={'H':'reference_apartment','O':'office','R':'retail','I':'factory'}

    def wait(coro):
        future=asyncio.ensure_future(coro)
        while not future.done():app.update()
        return future.result()

    def pose(position,quaternion):
        return Gf.Matrix4d().SetRotate(Gf.Quatd(float(quaternion[0]),Gf.Vec3d(*map(float,quaternion[1:])))).SetTranslateOnly(Gf.Vec3d(*map(float,position)))

    def load_task(task,model):
        nonlocal stage,stage_task,bindings,camera,camera_op,product,annotator,warmup_pending
        if stage_task==task:return
        if annotator is not None:annotator.detach([str(product.path)])
        if product is not None:product.destroy()
        product=None;annotator=None
        path=(figure/'_fixed_render/task_entries/factory'/f'{task}_replay.usda' if task[0]=='I'
              else figure/folders[task[0]]/'benchmark_replays'/f'{task}_replay.usda')
        result=wait(omni.usd.get_context().open_stage_async(str(path)))
        if not result[0]:raise RuntimeError(f'Cannot compose task scene: {task}: {result}')
        stage=omni.usd.get_context().get_stage();stage.SetEditTarget(stage.GetSessionLayer())
        omni.timeline.get_timeline_interface().stop()
        settings=json.loads((figure/'_fixed_render/scene_profiles'/f'{scene_names[task[0]]}.json').read_text())
        for key,value in settings['settings'].items():
            if isinstance(value,str):
                value=value.replace('@WORKSPACE@/runtime/xr1-741/active/figure_dojo/',str(figure)+'/')
                if key.endswith('cfgFilePath') and not Path(value).is_file():
                    raise FileNotFoundError('Required scene color-management profile: '+value)
            carb.settings.get_settings().set(key,value)
        carb.settings.get_settings().set('/app/asyncRendering',False)
        carb.settings.get_settings().set('/omni/replicator/captureOnPlay',False)
        mapping=json.loads((ROOT/'runtime_assets/humanoidbench/isaac_assets'/scene_names[task[0]]/'dual_render.json').read_text())['mappings']
        required=set(assets[task]['task']['objects']);covered=set();bindings=[]
        for row in mapping:
            bid=mj.mj_name2id(model,mj.mjtObj.mjOBJ_BODY,row['body']);prim=stage.GetPrimAtPath(row['path'])
            if bid<0 or not prim:continue
            x=UsdGeom.Xformable(prim);x.ClearXformOpOrder();x.SetResetXformStack(True)
            op=x.AddTransformOp(opSuffix='livePhysics');offset=Gf.Matrix4d(*np.asarray(row['offset']).ravel().tolist())
            visible=UsdGeom.Imageable(prim).GetVisibilityAttr()
            geoms=np.flatnonzero(model.geom_bodyid==bid)
            bindings.append((bid,op,offset,visible,geoms));covered.add(row['body'])
        additions=stage.GetPrimAtPath('/World/RecordedBodies')
        if additions:
            for prim in additions.GetChildren():
                name=prim.GetName();bid=mj.mj_name2id(model,mj.mjtObj.mjOBJ_BODY,name)
                if bid<0 or name in covered:continue
                x=UsdGeom.Xformable(prim);x.ClearXformOpOrder();x.SetResetXformStack(True)
                op=x.AddTransformOp(opSuffix='livePhysics')
                geoms=np.flatnonzero(model.geom_bodyid==bid)
                bindings.append((bid,op,Gf.Matrix4d(1.),UsdGeom.Imageable(prim).GetVisibilityAttr(),geoms))
                covered.add(name)
        missing=required-covered
        if missing:raise ValueError(f'{task}: live physics/USD bindings missing: {sorted(missing)}')
        camera=UsdGeom.Camera.Define(stage,'/World/GuoBenchPolicyCamera')
        x=UsdGeom.Xformable(camera.GetPrim());x.ClearXformOpOrder();camera_op=x.AddTransformOp()
        camera.GetFocalLengthAttr().Set(18.);camera.GetClippingRangeAttr().Set(Gf.Vec2f(.03,1000.))
        product=rep.create.render_product(camera.GetPath(),(640,480));annotator=rep.AnnotatorRegistry.get_annotator('rgb');annotator.attach([product])
        stage_task=task;report['task']=task;warmup_pending=True

    def register(request):
        settings=json.loads(str(request['settings']));task=settings['task_id']
        path=Path(str(request['model_path']));h=hashlib.sha256()
        with path.open('rb') as f:
            for b in iter(lambda:f.read(8<<20),b''):h.update(b)
        if h.hexdigest()!=str(request['model_sha']):raise ValueError('Registered physics model changed')
        model=mj.MjModel.from_binary_path(str(path))
        if model.nflex or model.nskin:raise ValueError('This renderer admits rigid task models only')
        # Episodes finish independently; a released slot must never reuse the
        # identity of another live connection with the same scene model.
        key=str(request['model_sha'])+'-'+uuid.uuid4().hex
        contexts[key]=dict(model=model,data=mj.MjData(model),task=task,settings=settings)
        load_task(task,model)
        return dict(status='READY',key=key,pid=os.getpid())

    def render(key,request):
        nonlocal warmup_pending
        started=time.monotonic();ctx=contexts[key];model,data=ctx['model'],ctx['data']
        load_task(ctx['task'],model)
        for field in MODEL_FIELDS:getattr(model,field)[:]=request['model_'+field]
        for field in DATA_FIELDS:getattr(data,field)[:]=request['data_'+field]
        data.time=float(request['sim_time']);mj.mj_forward(model,data)
        for bid,op,offset,visibility,geoms in bindings:
            op.Set(offset*pose(data.xpos[bid],data.xquat[bid]))
            if len(geoms):visibility.Set('invisible' if np.all(model.geom_rgba[geoms,3]<=0) else 'inherited')
        cid=int(ctx['settings']['camera_id'])
        rotation=data.cam_xmat[cid].reshape(3,3);matrix=Gf.Matrix4d(1.)
        matrix.SetRotate(Gf.Matrix3d(*rotation.T.ravel().tolist()));matrix.SetTranslateOnly(Gf.Vec3d(*data.cam_xpos[cid]))
        camera_op.Set(matrix)
        fovy=float(model.cam_fovy[cid]);vertical=2*18*np.tan(np.deg2rad(fovy)/2)
        camera.GetVerticalApertureAttr().Set(float(vertical));camera.GetHorizontalApertureAttr().Set(float(vertical*4/3))
        rounds=max(1,int(ctx['settings'].get('warmup_frames',16))) if warmup_pending else 1
        for _ in range(rounds):
            rep.orchestrator.step(rt_subframes=1,delta_time=0.0,pause_timeline=True,wait_for_render=True)
        warmup_pending=False
        rgb=np.asarray(annotator.get_data())[:,:,:3].copy()
        if rgb.dtype!=np.uint8 or rgb.shape!=(480,640,3):raise ValueError('Isaac policy RGB is malformed')
        # A camera facing a uniform surface, occluded by an object, or looking
        # outside the lit scene can produce a valid low-contrast observation.
        # Keep that observation; variance does not validate a sensor packet.
        if rgb.std()<=1:report['low_contrast_frames']=report.get('low_contrast_frames',0)+1
        report['frames']+=1;report['last_render_seconds']=time.monotonic()-started
        if report['frames']==1 or report['frames']%100==0:
            (args.output/'stats.json').write_text(json.dumps(report,indent=2))
        return dict(sequence=int(request['sequence']),sim_time=float(request['sim_time']),rgb=rgb)

    queue=Queue()
    try:
        with Server(str(args.socket),Handler) as server:
            server.queue=queue;Thread(target=server.serve_forever,daemon=True).start();report['status']='ready'
            print('READY headless Figure Dojo observations',flush=True)
            while True:
                op,key,request,future=queue.get()
                if op=='release':contexts.pop(key,None);continue
                try:future.set_result(register(request) if op=='register' else render(key,request))
                except Exception as error:traceback.print_exc();future.set_exception(error)
    finally:
        report['status']='closed';(args.output/'stats.json').write_text(json.dumps(report,indent=2));args.socket.unlink(missing_ok=True);app.close()


if __name__=='__main__':main()
