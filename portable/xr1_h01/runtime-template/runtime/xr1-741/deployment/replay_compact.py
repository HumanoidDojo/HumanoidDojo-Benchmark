"""Render archived native states; never advance physics or invoke a policy."""
import os
os.environ['MUJOCO_GL']='egl';os.environ['PYOPENGL_PLATFORM']='egl'
os.environ['__EGL_VENDOR_LIBRARY_FILENAMES']='/usr/share/glvnd/egl_vendor.d/10_nvidia.json'
import sys,json,argparse,subprocess,importlib.util
from pathlib import Path
import numpy as np,mujoco as mj
from OpenGL import GL
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
service=Path(__file__).resolve().parent.parent/'active/releases/outcome_compact_v2_20261202'
sys.path.insert(0,str(service))
from trajectory_archive import TrajectoryReader,NativeSnapshot
from simulation_visibility import hidden_geom_ids,apply_visibility
source=Path(__file__).with_name('mujoco_replay.py')
spec=importlib.util.spec_from_file_location('settings',source);settings=importlib.util.module_from_spec(spec);spec.loader.exec_module(settings)
reader=TrajectoryReader(a.input);assert reader.manifest['complete'];a.output.mkdir(parents=True,exist_ok=False)
times=[];ids=[]
for i,f in enumerate(reader.frames()):
 if f['phase']==1:ids.append(i);times.append(f['scored_step']*reader.manifest['physics_timestep_s'])
times=np.asarray(times);chosen=settings.sample_indices(times,20);selected={ids[j] for j in chosen}
m=mj.MjModel.from_binary_path(str(a.input/'model.mjb'));d=mj.MjData(m);native=NativeSnapshot();schema=reader.manifest['state_schema']
hidden=hidden_geom_ids(m,mj,reader.manifest['identity']['task'])
head=mj.mj_name2id(m,mj.mjtObj.mjOBJ_CAMERA,'guobench_ego');rig=None
if head<0:raise ValueError('Named guobench_ego camera required for this main-scene replay')

pelvis=mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,'g1_pelvis');assert pelvis>=0
m.vis.quality.shadowsize=4096;m.vis.quality.offsamples=4
opt=mj.MjvOption();opt.geomgroup[:]=[1,1,0,1,1,0];opt.sitegroup[:]=0
cam=mj.MjvCamera();mj.mjv_defaultCamera(cam);cam.distance=3.5;cam.elevation=-22;cam.azimuth=225
if reader.manifest["identity"]["task"] in ("H04","R05"):cam.distance=1.7;cam.elevation=-25;cam.azimuth=135
if reader.manifest["identity"]["task"]=="H09":cam.distance=1.7;cam.elevation=-55;cam.azimuth=135
if reader.manifest["identity"]["task"]=="H04":cam.elevation=-55
if reader.manifest["identity"]["task"]=="I01":cam.distance=1.7;cam.elevation=-55;cam.azimuth=45
renderer=mj.Renderer(m,height=480,width=640)
gl={k:GL.glGetString(getattr(GL,n)).decode() for k,n in [('vendor','GL_VENDOR'),('renderer','GL_RENDERER'),('version','GL_VERSION')]};settings.require_nvidia(gl)
video=a.output/'replay.mp4';log=(a.output/'ffmpeg.log').open('w');encoder=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','warning','-f','rawvideo','-pix_fmt','rgb24','-s','1280x480','-r','20','-i','pipe:0','-an','-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],stdin=subprocess.PIPE,stderr=log)
frames=[]
try:
 for i,f in enumerate(reader.frames()):
  if i not in selected:continue
  raw=f['state'];offset=0
  for e in schema:
   if e['name'].startswith('model.'):
    array=getattr(m,e['name'][6:]);array[:]=np.frombuffer(raw,dtype=e['dtype'],count=array.size,offset=offset).reshape(array.shape)
   offset+=e['bytes']
  native.restore(m,d,raw[offset:]);cam.lookat[:]=d.xpos[pelvis];cam.lookat[2]=1.0 if reader.manifest["identity"]["task"] in ("H04","I01","R05","H09") else max(.7,cam.lookat[2])
  views=[]
  for view in [cam,head]:
   renderer.update_scene(d,camera=cam if view==-1 else view,scene_option=opt);settings.apply_render_settings(renderer.scene,mj)
   apply_visibility(renderer.scene,mj,hidden)
   assert not any(g.objtype == mj.mjtObj.mjOBJ_GEOM and g.objid in hidden for g in renderer.scene.geoms[:renderer.scene.ngeom]), "Hidden geometry remained in display list"
   if view==-1:
    eye,forward,up=world_camera(m,d,(rig['parent_body'],rig['position_in_parent_m'],rig['forward_in_parent']))
    for glcam in renderer.scene.camera:
     glcam.pos[:]=eye;glcam.forward[:]=forward;glcam.up[:]=up
     glcam.frustum_top=.01*np.tan(np.deg2rad(rig['fovy_deg']/2));glcam.frustum_bottom=-glcam.frustum_top;glcam.frustum_center=0;glcam.frustum_width=0
   views.append(renderer.render().copy())
  rgb=np.concatenate(views,axis=1);encoder.stdin.write(rgb.tobytes());frames.append(dict(source_index=i,sim_time=f['scored_step']*reader.manifest['physics_timestep_s']))
  if len(frames)==1:Image.fromarray(rgb).save(a.output/'first.png')
 Image.fromarray(rgb).save(a.output/'last.png');encoder.stdin.close();rc=encoder.wait();assert rc==0
finally:
 renderer.close();log.close()
 if encoder.poll() is None:encoder.terminate();encoder.wait()
report=dict(complete=True,external_camera=dict(azimuth=cam.azimuth,elevation=cam.elevation,distance=cam.distance),hidden_geometry=[m.geom(i).name for i in sorted(hidden)],visibility_source_sha256=settings.digest(service/'simulation_visibility.py'),source=str(a.input),source_manifest_sha256=reader.manifest_sha256,model_sha256=reader.manifest['model_sha256'],video_sha256=settings.digest(video),gl=gl,settings_source_sha256=settings.digest(source),near_m=.01,far_m=1000,cull=False,shadows=True,shadowsize=4096,offsamples=4,ego_camera='guobench_ego' if rig is None else rig,ego_fovy=float(m.cam_fovy[head]) if rig is None else rig['fovy_deg'],fps=20,frames=frames,scored_seconds=float(times[-1]),physics_steps=0,policy_calls=0)
(a.output/'replay-render.json').write_text(json.dumps(report,indent=2));print(json.dumps(dict(video=str(video),frames=len(frames),scored_seconds=times[-1],gl=gl)))
