"""Bounded standing and finger-motion test; not a task-policy rollout."""
import hashlib,json,sys,time
from pathlib import Path
sys.path[:0]=['/opt/control','/bundle/python','/scenes/python']
import numpy as np,mujoco
from PIL import Image
from OpenGL import GL
from control_runtime import environment,control_step,state72,SonicMotionEncoder,SonicPolicyBackend,ALIASES
from g1_humanoidbench_cameras import world_camera,set_mujoco_camera
B=Path('/bundle');O=Path('/output')
def render(renderer,env,task,name,kind):
 model,data=env.model,env.data
 option=mujoco.MjvOption();option.geomgroup[:]=1;option.geomgroup[2]=option.geomgroup[5]=0;option.sitegroup[:]=0
 if kind=='ego':
  meta=json.loads((B/'training_camera_reference'/ALIASES[task]/'30hz/source_manifest.json').read_text())['camera_metadata']['ego_view']
  renderer.update_scene(data,scene_option=option)
  eye,forward,up=world_camera(model,data,(meta['parent_body'],meta['position_in_parent_m'],meta['forward_in_parent']))
  set_mujoco_camera(renderer.scene,eye,forward,up,fovy=meta['fovy_deg'])
  for geom in renderer.scene.geoms[:renderer.scene.ngeom]:
   if geom.objtype==mujoco.mjtObj.mjOBJ_GEOM and geom.objid>=0 and model.geom(geom.objid).name.startswith(('hb_d405_left_','hb_d405_right_')):geom.rgba[3]=0
 else:
  camera=mujoco.MjvCamera();mujoco.mjv_defaultCamera(camera)
  pelvis=data.xpos[model.body('g1_pelvis').id];forward=data.xmat[model.body('g1_pelvis').id].reshape(3,3)[:,0]
  camera.lookat[:]=pelvis;camera.lookat[2]=.85;camera.distance=1.6;camera.elevation=-35
  camera.azimuth=np.degrees(np.arctan2(forward[1],forward[0]))
  renderer.update_scene(data,camera=camera,scene_option=option)
 rgb=renderer.render()
 if rgb.shape!=(480,640,3) or rgb.dtype!=np.uint8 or float(rgb.std())<5:raise ValueError('Invalid/blank render')
 Image.fromarray(rgb).save(O/task/(name+'.png'))
 return dict(file=name+'.png',shape=list(rgb.shape),mean=float(rgb.mean()),std=float(rgb.std()),min=int(rgb.min()),max=int(rgb.max()))

def run(task):
 folder=O/task;folder.mkdir(exist_ok=False);started=time.monotonic()
 env,a=environment(task);m,d=env.model,env.data
 encoder=SonicMotionEncoder(sonic_root=B/'sonic');controller=SonicPolicyBackend(m,d,a,sonic_root=B/'sonic')
 before=d.qpos.copy()
 for invalid in (np.zeros(103),np.full(104,np.nan)):
  try:control_step(env,a,controller,invalid)
  except ValueError:pass
  else:raise ValueError('Invalid action accepted')
 if not np.array_equal(before,d.qpos) or controller.policy_ticks!=0:raise ValueError('Rejected action changed state')
 renderer=mujoco.Renderer(m,height=480,width=640,max_geom=20000)
 gl={k:GL.glGetString(v).decode() for k,v in [('vendor',GL.GL_VENDOR),('renderer',GL.GL_RENDERER),('version',GL.GL_VERSION)]}
 if 'NVIDIA' not in gl['vendor']:raise ValueError('Expected NVIDIA GPU rendering, no software fallback')
 q=np.tile(d.qpos[a.qa],(10,1));dq=np.zeros_like(q);root=slice(a.rootqa+3,a.rootqa+7);quats=np.tile(d.qpos[root],(10,1));encoder.reset_heading(quats[0],quats[0])
 hand=d.qpos[a.hand_qa].copy();hand0=hand.copy();states=[];frames=[];metrics=[];initial_root=d.qpos[a.rootqa:a.rootqa+3].copy()
 def save_state(label):
  states.append(dict(label=label,qpos=d.qpos.copy(),qvel=d.qvel.copy(),time=float(d.time)))
  frames.append(render(renderer,env,task,label+'-ego','ego'));frames.append(render(renderer,env,task,label+'-overview','overview'))
 save_state('initial');physics_count=0;clock=float(d.time);hand_start=None
 try:
  for tick in range(150):
   token,ed=encoder.encode_g1(q,dq,quats,d.qpos[root],playing=False)
   offset=0. if tick<100 else .04*np.sin(np.pi*(tick-100)/49)
   command,diag=control_step(env,a,controller,np.r_[token,hand+offset]);physics_count+=20
   state=state72(env,a)
   if state.shape!=(72,) or not np.isfinite(state).all():raise ValueError('Invalid state72')
   if not np.allclose(d.ctrl[a.hand_ids],a.hand_targets,atol=0,rtol=0):raise ValueError('Wuji target routing changed')
   if np.any(d.ctrl[a.acts]<a.limits[:,0]-1e-10) or np.any(d.ctrl[a.acts]>a.limits[:,1]+1e-10):raise ValueError('Body command outside limits')
   metrics.append(dict(tick=tick,time=float(d.time),pelvis_z=float(d.xpos[a.pelvis,2]),upright=float(d.xmat[a.pelvis].reshape(3,3)[2,2]),token_norm=float(np.linalg.norm(token)),hand_target_offset=float(offset),hand_q=d.qpos[a.hand_qa].tolist(),body_max_torque=float(np.max(np.abs(d.ctrl[a.acts])))))
   if tick==99:hand_start=d.qpos[a.hand_qa].copy();save_state('standing')
  save_state('final')
  if not np.isclose(d.time-clock,3.,atol=1e-8):raise ValueError('Physics/control cadence mismatch')
  response=np.max(np.abs(np.asarray([x['hand_q'] for x in metrics[100:]])-hand_start),axis=0)
  if min(response[:20].max(),response[20:].max())<1e-4:raise ValueError('No measured finger response on one hand')
  result=dict(status='passed',project='HumanoidDojo',task_id=task,trial=0,smoke_test=True,formal_denominator=0,control_ticks=150,physics_steps=physics_count,simulated_seconds=3.,physics_hz=1000,control_hz=50,
   invalid_action_checks=2,body_channels=29,hand_channels=40,state_dim=72,action_dim=104,hand_routing='Wuji40 overrides unused Dex3 padding; no hardware or DDS transport',hand_response_max_rad=dict(left=float(response[:20].max()),right=float(response[20:].max())),responding_hand_channels=int(np.sum(response>1e-4)),
   min_pelvis_z=min(x['pelvis_z'] for x in metrics),min_upright=min(x['upright'] for x in metrics),root_displacement_m=float(np.linalg.norm(d.qpos[a.rootqa:a.rootqa+3]-initial_root)),
   nonfinite_states=0,gl=gl,encoder=encoder.provenance,controller=controller.provenance,adapter=a.provenance,frames=frames,wall_seconds=time.monotonic()-started,
   scope='SONIC frozen-pose hold and scripted small finger motion; no VLA task policy, no formal trajectory collection')
  np.savez_compressed(folder/'states.npz',qpos=np.stack([x['qpos'] for x in states]),qvel=np.stack([x['qvel'] for x in states]),time=np.asarray([x['time'] for x in states]),labels=np.asarray([x['label'] for x in states]))
  result['states_sha256']=hashlib.sha256((folder/'states.npz').read_bytes()).hexdigest()
  result['scene_manifest_sha256']=hashlib.sha256(Path('/scenes/manifests/files.json').read_bytes()).hexdigest()
  (folder/'control-trace.json').write_text(json.dumps(metrics,indent=2))
  (folder/'result.json').write_text(json.dumps(result,indent=2));print(task,'passed',flush=True)
 finally:renderer.close();encoder.close();controller.close()
if __name__=='__main__':run(sys.argv[1])
