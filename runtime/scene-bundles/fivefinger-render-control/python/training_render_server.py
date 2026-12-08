"""Resident training-view Isaac stage shared by independent Wuji rollouts."""
import argparse
import asyncio
import importlib.util
import json
import os
from pathlib import Path
from queue import Queue
import sys
from threading import Thread
import time
import uuid

HERE=Path(__file__).resolve().parent
# Paths are supplied by the caller, never a workstation-specific default.
SERVICE=ROOT=PACK=None


def main():
    global SERVICE,ROOT,PACK
    parser=argparse.ArgumentParser()
    parser.add_argument('--runtime-root',type=Path,required=True,help='Installed runtime/xr1-741/active or compatible evaluation runtime')
    parser.add_argument('--scene-root',type=Path,required=True,help='Assembled fivefinger-cpu/bundle')
    parser.add_argument('--bundle-root',type=Path,default=HERE.parent)
    for name in ('socket','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--gpu',type=int,required=True)
    args=parser.parse_args()
    SERVICE=args.runtime_root.resolve()/'offline_eval_20261202';ROOT=args.bundle_root.resolve();PACK=ROOT/'Right80_Portable'
    sys.path[:0]=[str(SERVICE/'native_batch'),str(SERVICE),str(ROOT/'python'),str(SERVICE.parent/'releases/outcome_compact_v2_20261202')]
    args.output.mkdir(parents=True,exist_ok=True)
    from isaacsim import SimulationApp
    app=SimulationApp(dict(headless=True,renderer='RaytracedLighting',width=640,height=480,
        active_gpu=args.gpu,physics_gpu=0,multi_gpu=False,disable_viewport_updates=True,
        extra_args=['--/app/useFabricSceneDelegate=false','--/UJITSO/enabled=false',
                    '--/log/file='+str(args.output/'kit.log')]))
    import numpy as np
    import mujoco
    import carb
    import omni.usd
    import omni.timeline
    import omni.replicator.core as rep
    from pxr import Gf,Sdf,UsdGeom
    from render_server import Handler,Server
    from g1_humanoidbench_cameras import world_camera,capture_isaac_rgb,CameraFrameUnavailable
    from fullspeed import file_sha,write
    import runpy

    def wait(coro):
        task=asyncio.ensure_future(coro)
        while not task.done():app.update()
        return task.result()

    product=None
    try:
        wait(omni.usd.get_context().open_stage_async(str(PACK/'Open_MovingCamera.usdc')))
        stage=omni.usd.get_context().get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        template=ROOT/'python/training_visual_fixes.py'
        source=importlib.util.spec_from_file_location('training_render_source',template)
        source_module=importlib.util.module_from_spec(source);source.loader.exec_module(source_module)
        fix,guards=source_module.apply_sugar_opacity_fix(stage)
        timeline=omni.timeline.get_timeline_interface();timeline.stop()
        settings=carb.settings.get_settings()
        for key in ('/app/asyncRendering','/omni/replicator/asyncRendering','/exts/isaacsim.core.throttling/enable_async',
                    '/app/viewport/grid/enabled','/omni/replicator/captureOnPlay','/rtx/post/motionblur/enabled'):
            settings.set(key,False)
        settings.set('/rtx/post/aa/op',0)
        from load_visual import load
        visual,visual_data=load(args.scene_root.resolve())
        mujoco.mj_kinematics(visual,visual_data)

        def pose(model,data,index,geom=False):
            matrix=np.eye(4)
            matrix[:3,:3]=(data.geom_xmat[index] if geom else data.xmat[index]).reshape(3,3).T
            matrix[3,:3]=data.geom_xpos[index] if geom else data.xpos[index]
            if geom and model.geom_type[index]==mujoco.mjtGeom.mjGEOM_BOX:
                matrix[:3,:3]=np.diag(model.geom_size[index])@matrix[:3,:3]
            return Gf.Matrix4d(matrix.tolist())

        paths={name:'/World/'+name for name in ('foil_tray','grill','sausage_skewer_0','sausage_skewer_1',
            'sausage_skewer_2','white_mug','cleaning_dustpan','cleaning_brush','sweep_ball','oden_paper_cup')}
        paths.update(sugar_bowl='/World/sugar_bowl_set/sugar_bowl',sugar_cube_01='/World/sugar_bowl_set/sugar_cube_01',
                     oden_cooker='/World/oden_counter_set',oden_cooker_lid='/World/oden_counter_set/oden_lid')
        for i in range(visual.nbody):
            name=visual.body(i).name
            if name.startswith(('oden_fish_','oden_meat_','oden_surimi_')):
                paths[name]='/World/oden_counter_set/'+name.removeprefix('oden_')
        cache=UsdGeom.XformCache(0)
        registrations=[]
        for name,path in paths.items():
            prim=stage.GetPrimAtPath(path)
            if not prim:raise ValueError('Missing training USD prim '+path)
            offset=cache.GetLocalToWorldTransform(prim)*pose(visual,visual_data,visual.body(name).id).GetInverse()
            registrations.append((name,prim,offset))
        bindings=[]
        for name,prim,offset in registrations:
            xf=UsdGeom.Xformable(prim);xf.ClearXformOpOrder();xf.SetResetXformStack(True)
            bindings.append((name,False,xf.AddTransformOp(opSuffix='evaluation'),offset))
        hidden=[]
        for prim in stage.GetPrimAtPath('/World/G1').GetChildren():
            index=int(prim.GetName().split('_')[-1]);name=visual.geom(index).name
            if name.startswith(('hb_d405_left_','hb_d405_right_')):
                UsdGeom.Imageable(prim).MakeInvisible();hidden.append(prim)
            xf=UsdGeom.Xformable(prim);xf.ClearXformOpOrder();xf.SetResetXformStack(True)
            bindings.append((index,True,xf.AddTransformOp(opSuffix='evaluation'),Gf.Matrix4d(1.)))
        if len(hidden)!=24:raise ValueError('Training policy requires 24 hidden wrist-camera geoms')
        reference=ROOT/'training_camera_reference'
        profiles={}
        for task,task_folder in [('S01','ODEN'),('S02','S02'),('S03','S03'),('S04','COFFEE')]:
            for rate in (30,50):
                folder=reference/task_folder/f'{rate}hz'
                profiles[(task,rate)]=(folder/'render_profile.json',json.loads((folder/'source_manifest.json').read_text())['camera_metadata']['ego_view'])
        metadata=profiles[('S01',30)][1]
        camera_path=metadata['usd_camera']
        for prim in list(stage.Traverse()):
            if prim.IsA(UsdGeom.Camera) and str(prim.GetPath())!=camera_path:prim.SetActive(False)
        camera=UsdGeom.Camera.Define(stage,camera_path)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.01,1000))
        camera.ClearXformOpOrder();camera_op=camera.AddTransformOp()
        profile=runpy.run_path(str(PACK/'Store_Right80/apply_recording_profile.py'))
        product=rep.create.render_product(camera_path,(640,480))
        annotator=rep.AnnotatorRegistry.get_annotator('rgb');annotator.attach([product])
        contexts={};current=None;frames=0;warmup_pending=True
        args.socket.parent.mkdir(parents=True,exist_ok=True)
        with Server(str(args.socket),Handler) as server:
            server.queue=Queue();Thread(target=server.serve_forever,daemon=True).start()
            write(args.output/'ready.json',dict(pid=os.getpid(),renderer='Isaac RTX training USD',physics_steps=0,hidden_camera_geoms=24))
            while True:
                op,key,request,future=server.queue.get()
                try:
                    if op=='release':contexts.pop(key,None);continue
                    if op=='register':
                        warmup_pending=True
                        path=Path(str(request['model_path']))
                        if file_sha(path)!=str(request['model_sha']):raise ValueError('Model hash mismatch')
                        model=mujoco.MjModel.from_binary_path(str(path));data=mujoco.MjData(model)
                        config=json.loads(str(request['settings']))
                        registered=[]
                        for name,geom,transform,offset in bindings:
                            index=int(name) if geom else model.body(name).id
                            if geom:
                                vi=index
                                if (model.geom(index).name!=visual.geom(vi).name or
                                        model.body(int(model.geom_bodyid[index])).name!=visual.body(int(visual.geom_bodyid[vi])).name):
                                    raise ValueError('Training geometry ID or body mismatch '+str(index))
                                for field in ('geom_type','geom_size','geom_pos','geom_quat'):
                                    if not np.array_equal(getattr(model,field)[index],getattr(visual,field)[vi]):
                                        raise ValueError('Training geometry mismatch '+str(index)+' '+field)
                            registered.append((index,geom,transform,offset))
                        key=uuid.uuid4().hex
                        contexts[key]=(model,data,config,registered)
                        future.set_result(dict(status='READY',key=key,pid=os.getpid()));continue
                    model,data,config,registered=contexts[key]
                    signature=(config['task_id'],int(config['policy_hz']))
                    if current!=signature:
                        warmup_pending=True
                        profile_path,metadata=profiles[signature]
                        for attr,keyname in [(camera.CreateFocalLengthAttr,'focal_length_mm'),
                                             (camera.CreateHorizontalApertureAttr,'horizontal_aperture_mm'),
                                             (camera.CreateVerticalApertureAttr,'vertical_aperture_mm')]:attr(metadata[keyname])
                        profile['apply_recording_profile']([camera_path],profile_path)
                        current=signature
                    data.qpos[:]=request['qpos'];data.qvel[:]=request['qvel'];data.time=float(request['sim_time'])
                    mujoco.mj_kinematics(model,data);mujoco.mj_comPos(model,data);mujoco.mj_camlight(model,data)
                    with Sdf.ChangeBlock():
                        for index,geom,transform,offset in registered:transform.Set(offset*pose(model,data,index,geom))
                        rig=(metadata['parent_body'],metadata['position_in_parent_m'],metadata['forward_in_parent'])
                        eye,forward,up=world_camera(model,data,rig)
                        camera_op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*(eye+forward)),Gf.Vec3d(*up)).GetInverse())
                    for attempt in range(120 if frames==0 else 3):
                        try:
                            image=capture_isaac_rgb(rep.orchestrator,timeline,{'ego_view':annotator})['ego_view'];break
                        except CameraFrameUnavailable:app.update()
                    else:raise RuntimeError('Isaac produced no valid training-view image')
                    if image.shape!=(480,640,3) or image.dtype!=np.uint8:raise ValueError('Invalid camera dimensions')
                    if warmup_pending:
                        before_mean=float(image.mean());measures=[];previous=image.copy()
                        for _ in range(32):
                            image=capture_isaac_rgb(rep.orchestrator,timeline,{'ego_view':annotator})['ego_view']
                            measures.append(dict(mean=float(image.mean()),delta=float(np.abs(image.astype(float)-previous).mean())))
                            previous=image.copy()
                        write(args.output/('warmup-'+config['task_id']+'.json'),dict(frames=32,before_mean=before_mean,after_mean=float(image.mean()),measurements=measures,physics_steps=0,sim_time=float(data.time)))
                        warmup_pending=False
                    profile['assert_recording_profile']([camera_path],profiles[signature][0])
                    future.set_result(dict(rgb=image,sequence=request['sequence'],sim_time=request['sim_time']))
                    frames+=1
                    if frames==1 or frames%50==0:
                        write(args.output/'stats.json',dict(frames=frames,task=config['task_id'],contexts=len(contexts),
                            pid=os.getpid(),physics_steps=0,single_resident_stage=True))
                except BaseException as exc:
                    if future and not future.done():future.set_exception(exc)
                    raise
    finally:
        if product:product.destroy()
        app.close()


if __name__=='__main__':
    main()
