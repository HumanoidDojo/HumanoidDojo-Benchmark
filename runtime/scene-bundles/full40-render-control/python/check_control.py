"""Three-second frozen-pose and bounded finger motion; no task-policy evaluation."""
import sys,json,time,hashlib
from pathlib import Path
sys.path[:0]=['/opt/control',str(Path(__file__).parent)]
import numpy as np,mujoco
from PIL import Image
from OpenGL import GL
from full40 import environment,control_step,B,file_sha
from sonic_policy_backend import SonicMotionEncoder,SonicPolicyBackend
O=Path('/output');S=Path('/scenes')
def run(task):
 out=O/task;out.mkdir();start=time.monotonic();env,a,spec,case=environment(task,S);m,d=env.model,env.data
 encoder=SonicMotionEncoder(sonic_root=B/'runtime_assets/sonic');controller=SonicPolicyBackend(m,d,a,sonic_root=B/'runtime_assets/sonic')
 pose=d.qpos[a.qa].copy();root=slice(a.rootqa+3,a.rootqa+7);q=np.tile(pose[:29],(10,1));dq=np.zeros_like(q);quat=np.tile(d.qpos[root],(10,1));encoder.reset_heading(quat[0],quat[0])
 pre=d.qpos.copy()
 for invalid in [np.zeros(77),np.full(78,np.nan)]:
  try:control_step(env,a,controller,invalid)
  except ValueError:pass
  else:raise ValueError('Invalid action accepted')
 if not np.array_equal(d.qpos,pre) or controller.policy_ticks!=0:raise ValueError('Rejected action changed state')
 renderer=mujoco.Renderer(m,height=480,width=640,max_geom=30000);gl={k:GL.glGetString(v).decode() for k,v in [('vendor',GL.GL_VENDOR),('renderer',GL.GL_RENDERER)]}
 if 'NVIDIA' not in gl['vendor']:raise ValueError('No NVIDIA renderer')
 states=[];frames=[];metrics=[];initial_root=d.qpos[a.rootqa:a.rootqa+3].copy()
 def save(label):
  packet={f'model_{name}':getattr(m,name).copy() for name in ['body_pos','body_quat','geom_pos','geom_quat','geom_rgba','geom_group','geom_contype','geom_conaffinity','geom_size','site_pos','site_quat','site_size','site_rgba','mat_rgba','light_pos','light_dir']}
  packet.update({f'data_{name}':getattr(d,name).copy() for name in ['qpos','qvel','act','ctrl','mocap_pos','mocap_quat','eq_active']});packet['time']=np.array(d.time)
  path=out/(label+'.npz');np.savez_compressed(path,**packet);states.append(dict(label=label,file=path.name,sha256=file_sha(path)))
  renderer.update_scene(d,camera=env.camera_id,scene_option=env.options);rgb=renderer.render()
  if rgb.shape!=(480,640,3) or rgb.dtype!=np.uint8 or rgb.std()<1:raise ValueError('Invalid render')
  Image.fromarray(rgb).save(out/(label+'.png'));frames.append(dict(file=label+'.png',std=float(rgb.std())))
 try:
  save('initial');standing=None
  for tick in range(150):
   token,_=encoder.encode_g1(q,dq,quat,d.qpos[root],playing=False)
   # Opposite signed movements respect mirrored hand joint conventions.
   offset=0. if tick<100 else .04*np.sin(np.pi*(tick-100)/49)
   hands=pose[29:]+offset*np.r_[np.ones(7),-np.ones(7)]
   control_step(env,a,controller,np.r_[token,hands])
   if np.any(d.ctrl[a.acts]<a.limits[:,0]-1e-10) or np.any(d.ctrl[a.acts]>a.limits[:,1]+1e-10):raise ValueError('Torque limit exceeded')
   metrics.append(dict(tick=tick,time=float(d.time),upright=float(d.xmat[a.pelvis].reshape(3,3)[2,2]),pelvis_z=float(d.xpos[a.pelvis,2]),hand_q=d.qpos[a.qa[29:]].tolist()))
   if tick==99:standing=d.qpos[a.qa[29:]].copy();save('standing')
  save('final')
  if not np.isclose(d.time,3.,atol=1e-8):raise ValueError('Cadence mismatch')
  response=np.max(np.abs(np.array([x['hand_q'] for x in metrics[100:]])-standing),axis=0)
  if min(response[:7].max(),response[7:].max())<1e-4:raise ValueError('No measured response on one hand')
  result=dict(status='passed',public_task=task,runtime_task=spec['task_id'],trial=0,model_sha256=spec['model_sha256'],case_sha256=case['sha256'],states=states,frames=frames,gl=gl,physics_steps=1500,control_steps=150,seconds=3.,body_channels=29,hand_channels=14,action_dim=78,state_joint_dim=43,invalid_action_checks=2,responding_hand_channels=int((response>1e-4).sum()),min_upright=min(x['upright'] for x in metrics),min_pelvis_z=min(x['pelvis_z'] for x in metrics),root_displacement_m=float(np.linalg.norm(d.qpos[a.rootqa:a.rootqa+3]-initial_root)),adapter=a.provenance,controller=controller.provenance,encoder=encoder.provenance,formal_denominator=0,wall_seconds=time.monotonic()-start)
  (out/'result.json').write_text(json.dumps(result,indent=2));(out/'trace.json').write_text(json.dumps(metrics));print(task,'passed',flush=True)
 finally:renderer.close();encoder.close();controller.close()
if __name__=='__main__':run(sys.argv[1])
