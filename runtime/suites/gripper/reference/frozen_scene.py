"""Live R06 / Dex3 physics, deterministic resets, synchronized contact-depth tactile."""
from pathlib import Path
import sys,json,hashlib
import numpy as np,mujoco
from common import HERE
sys.path.insert(0,'/home/wbc/BenchMark/robocasa-tools')
import g1_tactile

class FrozenScene:
 def __init__(self,task='R06',episode=20):
  assert task=='R06';self.task_id=task;self.folder=HERE/'scene';self.renderer=None;self.scoring=None;self.tactile_every_step=False
  self.model=m=mujoco.MjModel.from_binary_path(str(self.folder/'dynamic.mjb'));self.data=mujoco.MjData(m)
  self._model_hash=hashlib.sha256((self.folder/'dynamic.mjb').read_bytes()).hexdigest();self.meta={'state_spec':int(mujoco.mjtState.mjSTATE_INTEGRATION)}
  self.config={'mujoco_version':mujoco.__version__};self.physics_steps=0
  info=json.loads((HERE.parent/'dex3_six_models_40000_20261207/evaluation_preflight/training_data/meta/info.json').read_text())
  names=info['features']['observation.state']['names'][:43];self.body_joint_names=['g1_'+n for n in names[:29]];self.hand_joint_names=['g1_'+n for n in names[29:]]
  self.body_qa=np.array([m.jnt_qposadr[m.joint(n).id] for n in self.body_joint_names]);self.body_va=np.array([m.jnt_dofadr[m.joint(n).id] for n in self.body_joint_names]);self.body_act=np.array([m.actuator(n).id for n in self.body_joint_names])
  self.hand_qa=np.array([m.jnt_qposadr[m.joint(n).id] for n in self.hand_joint_names]);self.hand_va=np.array([m.jnt_dofadr[m.joint(n).id] for n in self.hand_joint_names]);self.hand_act=np.array([m.actuator(n).id for n in self.hand_joint_names]);self.hand_joint_bounds=np.array([m.jnt_range[m.joint(n).id] for n in self.hand_joint_names])
  # Actions retain teleop DDS thumb-first order; state metadata is index-first.
  action_names=['g1_'+side+'_hand_'+joint+'_joint' for side in ('left','right') for joint in ('thumb_0','thumb_1','thumb_2','index_0','index_1','middle_0','middle_1')]
  self.action_to_state_hand=np.array([action_names.index(n) for n in self.hand_joint_names])
  layout=json.loads((HERE.parent/'gripper_tacmap_latest_20261202/tactile_layout.json').read_text());g1_tactile.load_layout=lambda:layout;g1_tactile.taxels=lambda:layout['taxels']
  self.sensor=g1_tactile.SimTaxels(m,self.data,virtual_mounts=True);assert self.sensor.valid.all()
  self.isrobot=np.array([m.body(i).name.startswith('g1_') for i in range(m.nbody)]);self.pelvis_body=m.body('g1_pelvis').id;self.reset(episode)
 def reset(self,index=20):
  self.training_episode=index;self.reset_index=index;m,d=self.model,self.data
  with np.load(self.folder/f'reset_{index:03d}.npz') as z:
   m.body_pos[:]=z['body_pos'];m.body_quat[:]=z['body_quat'];mujoco.mj_resetData(m,d);d.qpos[:]=z['qpos'];d.qvel[:]=z['qvel'];expected=z['expected_state'].copy()
  mujoco.mj_forward(m,d);self.physics_steps=0;self.hand_targets=d.qpos[self.hand_qa].copy();self._projected_gravity=(d.xmat[self.pelvis_body].reshape(3,3).T@np.array([0,0,-1.])).astype(np.float32)
  self.refresh_tactile();np.testing.assert_allclose(self.training_state(),expected,atol=2e-7,rtol=0)
  return self.observe()
 def _kinematics(self):
  mujoco.mj_kinematics(self.model,self.data);mujoco.mj_comPos(self.model,self.data);mujoco.mj_camlight(self.model,self.data)
 def observation_state(self):return np.r_[self.data.qpos[self.body_qa],self.data.qpos[self.hand_qa],self._projected_gravity].astype(np.float32)
 def training_state(self):return self.observation_state()
 def observe(self,rgb=False):return {'observation.state':self.training_state(),'sim_time':float(self.data.time)}
 def integration_state(self):
  a=np.empty(mujoco.mj_stateSize(self.model,self.meta['state_spec']));mujoco.mj_getState(self.model,self.data,a,self.meta['state_spec']);return a
 def refresh_tactile(self):
  m,d,s=self.model,self.data,self.sensor;depth=np.zeros(66,np.float32)
  for c in d.contact:
   if np.any(c.geom<0):continue
   dep=max(0.,float(c.includemargin)-float(c.dist))
   if dep<=0:continue
   bodies=m.geom_bodyid[c.geom]
   for end,sign in [(0,1.),(1,-1.)]:
    body=int(bodies[end]);other=int(bodies[1-end]);patches=s.by_body.get(body)
    if not patches or self.isrobot[other]:continue
    rot=d.xmat[body].reshape(3,3).T;surface=c.pos+(.5 if end==1 else -.5)*c.dist*c.frame[:3];point=rot@(surface-d.xpos[body]);normal=rot@(sign*c.frame[:3])
    for patch in patches:
     idx=s.locate(patch,point,normal)
     if idx is not None:depth[idx]=max(depth[idx],dep);break
  self.tactile=np.clip(depth/np.float32(.015),0,1).reshape(2,1,3,11)
 def advance_sonic(self,motors,hands):
  m,d=self.model,self.data
  torque=motors[:,2]*(motors[:,0]-d.qpos[self.body_qa])+motors[:,3]*(motors[:,1]-d.qvel[self.body_va])+motors[:,4]
  d.qfrc_applied[:]=0;d.xfrc_applied[:]=0;d.ctrl[self.body_act]=np.clip(torque,*m.actuator_ctrlrange[self.body_act].T)
  goal=np.clip(hands,*self.hand_joint_bounds.T);self.hand_targets+=np.clip(goal-self.hand_targets,-1.5*m.opt.timestep,1.5*m.opt.timestep)
  d.ctrl[self.hand_act]=np.clip(6*(self.hand_targets-d.qpos[self.hand_qa])-.15*d.qvel[self.hand_va],-.6,.6)
  mujoco.mj_step(m,d);self.physics_steps+=1;self._projected_gravity=(d.xmat[self.pelvis_body].reshape(3,3).T@np.array([0.,0.,-1.])).astype(np.float32)
  if self.tactile_every_step:self.refresh_tactile()
  if self.scoring is not None:self.scoring.capture_step()
 def close(self):pass

class FrozenAdapter:
 """SONIC DDS state transport; deliberately has no model-mutating initializer."""
 def __init__(self,env):
  self.env=env;self.model=env.model;self.data=env.data;self.transport=None
  self.command=None;self.exchange_step=-2
  self.qa=env.body_qa;self.va=env.body_va;self.acts=env.body_act
  m=self.model;free=m.joint('g1_floating_base_joint').id
  self.rootqa=m.jnt_qposadr[free];self.rootva=m.jnt_dofadr[free];self.torso=m.body('g1_torso_link').id
 def snapshot(self):
  import mujoco
  m,d,q,v=self.model,self.data,self.rootqa,self.rootva;velocity=np.zeros(6)
  mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_BODY,self.torso,velocity,1)
  return np.concatenate(([d.time],d.qpos[self.qa],d.qvel[self.va],d.qacc[self.va],d.actuator_force[self.acts],d.qpos[q:q+7],d.qvel[v:v+6],d.qacc[v:v+6],d.xquat[self.torso],velocity[[3,4,5,0,1,2]],np.zeros(28)))
 def exchange(self):return self.transport.exchange(self.snapshot())
 def step(self,hands):
  # Office cadence: publish/read DDS at 500 Hz, recompute PD and physics at 1 kHz.
  if self.command is None or self.env.physics_steps-self.exchange_step>=2:
   self.command=np.asarray(self.exchange());self.exchange_step=self.env.physics_steps
  cmd=self.command
  if cmd.size not in (219,225) or not np.isfinite(cmd).all():raise ValueError('Invalid SONIC command')
  if cmd[215]>.25:raise TimeoutError('SONIC body command stale')
  self.env.advance_sonic(cmd[:145].reshape(29,5),hands)
  if not np.isfinite(self.env.integration_state()).all():raise FloatingPointError('Nonfinite physics')
