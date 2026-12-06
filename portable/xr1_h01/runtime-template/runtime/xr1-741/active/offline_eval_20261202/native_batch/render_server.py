"""One Isaac stage, exact per-model MuJoCo kinematics, serialized RGB requests."""
import argparse,asyncio,hashlib,json,os,socket,sys,time,traceback,signal,uuid
from pathlib import Path
from queue import Queue
from concurrent.futures import Future
from socketserver import BaseRequestHandler,ThreadingUnixStreamServer
from threading import Thread
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from isaac_transport import send,receive
from isaac_bridge import MODEL_FIELDS,DATA_FIELDS

class Handler(BaseRequestHandler):
    def handle(self):
        key=None
        try:
            self.request.settimeout(600)
            request=receive(self.request)
            if str(request.get('op'))!='register':raise ValueError('Registration required')
            future=Future();self.server.queue.put(('register',None,request,future));response=future.result(timeout=300)
            key=str(response['key']);send(self.request,**response)
            while True:
                request=receive(self.request);future=Future();self.server.queue.put(('render',key,request,future))
                send(self.request,**future.result(timeout=300))
        except (EOFError,BrokenPipeError,ConnectionResetError,socket.timeout):pass
        except Exception as error:
            traceback.print_exc()
            try:send(self.request,error=f'{type(error).__name__}: {error}')
            except Exception:pass
        finally:
            if key:self.server.queue.put(('release',key,None,None))
class Server(ThreadingUnixStreamServer):
    daemon_threads=True
    request_queue_size=32

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--socket',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--reference',action='store_true');parser.add_argument('--verify',action='store_true');parser.add_argument('--recording-only',action='store_true');args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    preview=None if args.recording_only else PreviewPublisher(Path(os.environ.get('GUOBENCH_PREVIEW_ROOT',str(Path(__file__).resolve().parent/'pending_preview_frames'))),fps=6)
    os.environ['OMNI_KIT_ACCEPT_EULA']='YES'
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':True,'renderer':'RayTracedLighting','width':640,'height':480,'anti_aliasing':4,
        'extra_args':['--/app/useFabricSceneDelegate=false']})
    import carb,mujoco as mj,numpy as np,omni.usd,omni.timeline,omni.replicator.core as rep
    from pxr import Gf,Tf,UsdGeom,UsdLux,UsdPhysics
    from mujoco.usd.exporter import USDExporter
    from geometry_cache import GeometryCache
    assert mj.__version__=='3.3.1'
    def sha(*arrays):
        h=hashlib.sha256()
        for a in arrays:h.update(memoryview(np.ascontiguousarray(a)).cast('B'))
        return h.hexdigest()
    carb.settings.get_settings().set('/rtx/post/aa/op',4)
    contexts={};shadow=None;timing_sums={};timing_count=0;exporter=None;texture_signature=None;camera=None;camera_op=None;headlight_op=None;product=None;annotator=None
    option=mj.MjvOption();timeline=omni.timeline.get_timeline_interface();timeline.stop()
    carb.settings.get_settings().set('/omni/replicator/captureOnPlay',False)
    carb.settings.get_settings().set('/app/asyncRendering',False)
    report={'pid':os.getpid(),'frames':0,'physics_steps':0,'physx_steps':0,'shared_process':True,'render_product_count':1,'status':'ready','office_source_renderer':'Isaac 6.2 RealTimePathTracing','runtime_renderer':'Isaac 5.1 RayTracedLighting','pixel_equivalence_certified':False}
    class ExactExporter(USDExporter):
        geometry_keys=None
        fast_updates=not args.reference
        def _update_geoms(self):
            if not self.fast_updates:return super()._update_geoms()
            if not hasattr(self,'geometry_cache'):self.geometry_cache=GeometryCache()
            self.geometry_cache.update(self,mj)
        def _get_geom_name(self,geom):
            if geom.objtype==mj.mjtObj.mjOBJ_GEOM:
                identity=self.geometry_keys[geom.objid]
            else:
                identity=f'{mj.mj_id2name(self.model,geom.objtype,geom.objid)}_{geom.objtype}_{geom.objid}_{geom.segid}'
            # Shape/material identity avoids reusing an asset changed in H07.
            arrays=(geom.rgba,geom.size if geom.objtype==mj.mjtObj.mjOBJ_GEOM else np.empty(0))
            if not self.fast_updates:return Tf.MakeValidIdentifier(identity+'_'+sha(*arrays)[:12])
            if not hasattr(self,'name_cache'):self.name_cache={}
            key=(identity,arrays[0].tobytes(),arrays[1].tobytes())
            if key not in self.name_cache:self.name_cache[key]=Tf.MakeValidIdentifier(identity+'_'+sha(*arrays)[:12])
            return self.name_cache[key]
    def register(request):
        nonlocal texture_signature,exporter,shadow
        model_sha=str(request['model_sha']);key=model_sha+'-'+uuid.uuid4().hex;settings=json.loads(str(request['settings']))
        if key not in contexts:
            path=Path(str(request['model_path']))
            h=hashlib.sha256()
            with path.open('rb') as f:
                for b in iter(lambda:f.read(8<<20),b''):h.update(b)
            if h.hexdigest()!=model_sha:raise ValueError('Registered model hash mismatch')
            model=mj.MjModel.from_binary_path(str(path))
            hidden=[i for i in range(model.ngeom) if model.geom(i).name.startswith('hb_d405_')]
            settings['hidden_wrist_geom_ids']=hidden
            if model.nflex or model.nskin:raise ValueError('Shared rigid-scene renderer requires nflex=nskin=0')
            signature=sha(model.tex_data,model.tex_type,model.tex_height,model.tex_width,model.tex_nchannel)
            if texture_signature is not None and signature!=texture_signature:raise ValueError('Texture atlas differs between task models')
            texture_signature=signature
            mesh_keys=[]
            for i in range(model.nmesh):
                va,vn=int(model.mesh_vertadr[i]),int(model.mesh_vertnum[i]);fa,fn=int(model.mesh_faceadr[i]),int(model.mesh_facenum[i])
                na,nn=int(model.mesh_normaladr[i]),int(model.mesh_normalnum[i]);ta,tn=int(model.mesh_texcoordadr[i]),int(model.mesh_texcoordnum[i])
                mesh_keys.append(sha(model.mesh_vert[va:va+vn],model.mesh_face[fa:fa+fn],model.mesh_normal[na:na+nn],model.mesh_texcoord[ta:ta+tn] if ta>=0 else np.empty(0)))
            keys=[]
            for i in range(model.ngeom):
                name=mj.mj_id2name(model,mj.mjtObj.mjOBJ_GEOM,i) or f'unnamed_{i}'
                asset=mesh_keys[int(model.geom_dataid[i])] if model.geom_type[i]==mj.mjtGeom.mjGEOM_MESH else sha(model.geom_size[i])
                mat=int(model.geom_matid[i]);material=sha(model.mat_texid[mat],model.mat_texrepeat[mat],model.mat_rgba[mat],np.array([model.mat_shininess[mat],model.mat_specular[mat],model.mat_reflectance[mat]])) if mat>=0 else 'no_material'
                keys.append(f'{name}_{model.geom_type[i]}_{asset[:12]}_{material[:12]}')
            contexts[key]={'model':model,'data':mj.MjData(model),'sizes':model.geom_size.copy(),'keys':keys,'settings':settings,'users':0}
            if exporter is None:
                exporter=ExactExporter(model,height=480,width=640,camera_names=[],output_directory='usd',output_directory_root=str(args.output),max_geom=max(10000,model.ngeom+1000),light_intensity=settings['lighting'].get('authored_light_intensity',3000),verbose=False)
                exporter.texture_files=[str((Path(exporter.frames_directory)/p).resolve()) for p in exporter.texture_files]
                if args.verify:
                    shadow=ExactExporter(model,height=480,width=640,camera_names=[],output_directory='reference-usd',output_directory_root=str(args.output),max_geom=max(10000,model.ngeom+1000),light_intensity=settings['lighting'].get('authored_light_intensity',3000),verbose=False)
                    shadow.fast_updates=False
        elif contexts[key]['settings']!=settings:raise ValueError('Shared model camera/settings mismatch')
        contexts[key]['preview_output']=str(request.get('observation_output',request['model_path'])).removesuffix('/isaac/model.mjb')
        contexts[key]['users']+=1
        return {'status':'READY','key':key,'pid':os.getpid()}
    def render(key,request):
        nonlocal camera,camera_op,headlight_op,product,annotator,timing_count
        begin=time.monotonic()
        ctx=contexts[key];model,data,settings=ctx['model'],ctx['data'],ctx['settings']
        for field in MODEL_FIELDS:getattr(model,field)[:]=request['model_'+field]
        for field in DATA_FIELDS:getattr(data,field)[:]=request['data_'+field]
        if not np.array_equal(ctx['sizes'],model.geom_size):raise ValueError('Unexpected geometry scaling')
        for gid in settings.get('hidden_wrist_geom_ids',[]):model.geom_rgba[gid,3]=0
        data.time=float(request['sim_time']);mj.mj_forward(model,data)
        option.geomgroup[:]=request['geomgroup'];option.sitegroup[:]=request['sitegroup']
        exporter.model=model;exporter.geometry_keys=ctx['keys'];exporter.updates=0 if camera is None else 1
        before_geoms=len(exporter.geom_refs)
        prepared=time.monotonic()
        if not exporter.fast_updates:
            for geom in exporter.geom_refs.values():geom.update_visibility(False,1)
        exporter.update_scene(data,scene_option=option)
        if not exporter.fast_updates:
            for geom in exporter.scene.geoms[:exporter.scene.ngeom]:
                name=exporter._get_geom_name(geom)
                if name in exporter.geom_refs:exporter.geom_refs[name].update_visibility(bool(geom.rgba[3]>0),1)
        usd_updated=time.monotonic()
        if shadow is not None:
            shadow.model=model;shadow.geometry_keys=ctx['keys'];shadow.updates=0 if report['frames']==0 else 1
            for ref in shadow.geom_refs.values():ref.update_visibility(False,1)
            shadow.update_scene(data,scene_option=option)
            for geom in shadow.scene.geoms[:shadow.scene.ngeom]:
                shadow.geom_refs[shadow._get_geom_name(geom)].update_visibility(bool(geom.rgba[3]>0),1)
            if exporter.geom_refs.keys()!=shadow.geom_refs.keys():raise ValueError('Geometry cache changed the set of USD assets')
            for name,ref in exporter.geom_refs.items():
                old=shadow.geom_refs[name]
                if ref.usd_xform.GetVisibilityAttr().Get(1)!=old.usd_xform.GetVisibilityAttr().Get(1):raise ValueError('Geometry visibility differs: '+name)
                left,right=ref.usd_xform.GetOrderedXformOps(),old.usd_xform.GetOrderedXformOps()
                if len(left)!=len(right):raise ValueError('Transform operations differ: '+name)
                for a,b in zip(left,right):
                    if a.GetOpType()!=b.GetOpType() or not np.array_equal(np.asarray(a.Get(1)),np.asarray(b.Get(1))):raise ValueError('USD transform differs: '+name)
        validated=time.monotonic()
        if camera is None:
            stage=exporter.stage;UsdGeom.SetStageMetersPerUnit(stage,1.0)
            for prim in stage.Traverse():
                if prim.IsA(UsdPhysics.Scene) or prim.HasAPI(UsdPhysics.RigidBodyAPI):raise ValueError('Unexpected physics schema')
            camera=UsdGeom.Camera.Define(stage,'/World/EgoCamera');camera.CreateClippingRangeAttr().Set(Gf.Vec2f(.01,1000))
            camera.CreateHorizontalApertureAttr().Set(24.);camera.CreateVerticalApertureAttr().Set(18.);camera_op=camera.AddTransformOp()
            dome=UsdLux.DomeLight.Define(stage,'/World/EvaluationAmbient');dome.CreateIntensityAttr().Set(float(settings['lighting']['dome_intensity']))
            light=UsdLux.SphereLight.Define(stage,'/World/EvaluationHeadlight');light.CreateIntensityAttr().Set(float(settings['lighting']['headlight_intensity']))
            ambient=UsdLux.DomeLight.Define(stage,'/World/OfficeAmbientFill');ambient.CreateIntensityAttr().Set(float(settings['lighting'].get('ambient_intensity',1000)))
            UsdLux.ShadowAPI.Apply(ambient.GetPrim()).CreateShadowEnableAttr().Set(False)
            light.CreateRadiusAttr().Set(.001);light.CreateNormalizeAttr().Set(True);headlight_op=light.AddTranslateOp()
            future=asyncio.ensure_future(omni.usd.get_context().attach_stage_async(stage))
            while not future.done():app.update()
            ok,message=future.result()
            if not ok:raise RuntimeError(message)
        first_frame='camera' not in ctx
        if first_frame:
            path='/World/ClientCamera_'+key[-32:]
            view=UsdGeom.Camera.Define(exporter.stage,path)
            view.CreateClippingRangeAttr().Set(Gf.Vec2f(.01,1000))
            view.CreateHorizontalApertureAttr().Set(24.);view.CreateVerticalApertureAttr().Set(18.)
            ctx['camera'],ctx['camera_op'],ctx['camera_path']=view,view.AddTransformOp(),path
        camera,camera_op=ctx['camera'],ctx['camera_op']
        if product is None:
            product=rep.create.render_product(ctx['camera_path'],(640,480))
            annotator=rep.AnnotatorRegistry.get_annotator('rgb');annotator.attach([product])
        # A camera cut switches the single render target between independent
        # environment cameras, bounding RTX allocation to one frame buffer.
        product.hydra_texture.camera_path=ctx['camera_path']
        cid=settings['camera_id'];rotation=data.cam_xmat[cid].reshape(3,3);eye=data.cam_xpos[cid]
        camera.CreateFocalLengthAttr().Set(float(18./(2*np.tan(np.deg2rad(model.cam_fovy[cid])/2))))
        headlight_op.Set(Gf.Vec3d(*map(float,eye)))
        camera_op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float,eye)),Gf.Vec3d(*map(float,eye-rotation[:,2])),Gf.Vec3d(*map(float,rotation[:,1]))).GetInverse())
        timeline.set_current_time(1/60)
        if first_frame or len(exporter.geom_refs)!=before_geoms:
            for _ in range(settings['warmup_frames']):app.update()
        camera_updated=time.monotonic()
        before=timeline.get_current_time();rep.orchestrator.step(rt_subframes=settings['rt_subframes'],pause_timeline=True,delta_time=0.,wait_for_render=True)
        if timeline.is_playing() or abs(timeline.get_current_time()-before)>1e-9:raise RuntimeError('Renderer advanced timeline')
        rendered=time.monotonic()
        raw=annotator.get_data();raw=raw['data'] if isinstance(raw,dict) else raw
        rgb=np.ascontiguousarray(np.asarray(raw)[:,:,:3],dtype=np.uint8)
        if rgb.shape!=(480,640,3) or rgb.std()<=5:raise ValueError('Invalid shared render')
        finished=time.monotonic()
        if report['frames']>=8:
            sample={'prepare_s':prepared-begin,'usd_update_s':usd_updated-prepared,'verification_s':validated-usd_updated,'camera_s':camera_updated-validated,'rtx_s':rendered-camera_updated,'readback_s':finished-rendered}
            timing_count+=1
            for name,value in sample.items():timing_sums[name]=timing_sums.get(name,0.)+value
            report['mean_timing']={name:value/timing_count for name,value in timing_sums.items()}
        if exporter.fast_updates:
            report['transform_writes']=exporter.geometry_cache.updated;report['transform_writes_skipped']=exporter.geometry_cache.skipped
        report['reference_equivalence_verified']=bool(args.verify);report['fast_geometry_updates']=exporter.fast_updates
        report.update(frames=report['frames']+1,status='rendering',active_models=len(contexts),geom_assets=len(exporter.geom_refs),last_frame_at=time.time())
        if report['frames']%8==0:
            temp=args.output/'stats.tmp';temp.write_text(json.dumps(report));temp.replace(args.output/'stats.json')
        if preview is not None:preview.offer(ctx['preview_output'],rgb,int(request['sequence']),float(request['sim_time']))
        return {'sequence':request['sequence'],'sim_time':request['sim_time'],'rgb':rgb}
    def interrupted(*_):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupted)
    try:
        with Server(str(args.socket),Handler) as server:
            server.queue=Queue(maxsize=32);Thread(target=server.serve_forever,daemon=True).start()
            (args.output/'ready.json').write_text(json.dumps(report))
            while True:
                op,key,request,future=server.queue.get()
                if op=='release':
                    if key in contexts:
                        contexts[key]['users']-=1
                        if contexts[key]['users']==0:
                            ctx=contexts.pop(key)
                            # Camera prims are tiny; retain until stage teardown.
                    continue
                try:future.set_result(register(request) if op=='register' else render(key,request))
                except Exception as error:
                    traceback.print_exc();future.set_exception(error)
    except BaseException as error:
        report['error']=f'{type(error).__name__}: {error}';traceback.print_exc()
        raise
    finally:
        report['status']='closed';(args.output/'stats.json').write_text(json.dumps(report,indent=2));args.socket.unlink(missing_ok=True);app.close()
if __name__=='__main__':main()
