"""G1 adapter for NVIDIA GR00T WBC Balance/Walk ONNX models.
Observation layout and scales follow upstream sim2mujoco GearWbcController.
Upstream: NVlabs/GR00T-WholeBodyControl (Apache-2.0 code; NVIDIA model license).
Weights/provenance/licenses are stored in models/groot_wbc. Simulation only.
"""
from collections import deque
from pathlib import Path
import numpy as np,mujoco,onnxruntime as ort
ROOT=Path(__file__).resolve().parents[2]
class GrootWBC:
 def __init__(self,env):
  self.env=env;m=env.model
  if not env.robot:raise ValueError('G1 robot required')
  self.acts=np.array([a for a in range(m.nu) if '_hand_' not in m.actuator(a).name]);assert len(self.acts)==29
  self.joints=m.actuator_trnid[self.acts,0];self.qa=m.jnt_qposadr[self.joints];self.va=m.jnt_dofadr[self.joints]
  self.allj=m.actuator_trnid[:,0];self.allqa=m.jnt_qposadr[self.allj];self.allva=m.jnt_dofadr[self.allj]
  self.pelvis=m.body('g1_pelvis').id;j=m.body_jntadr[self.pelvis];self.rootqa=m.jnt_qposadr[j];self.rootva=m.jnt_dofadr[j]
  self.defaults=np.array([-.1,0,0,.3,-.2,0]*2+[0]*17,float)
  self.kp=np.full(m.nu,8.);self.kd=np.full(m.nu,.08)
  self.kp[self.acts]=[150,150,150,200,40,40]*2+[250]*3+[100,100,40,40,20,20,20]*2
  self.kd[self.acts]=[2,2,2,4,2,2]*2+[5]*3+[5,5,2,2,2,2,2]*2
  m.opt.integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  m.actuator_gainprm[:,0]=self.kp;m.actuator_biastype[:]=mujoco.mjtBias.mjBIAS_AFFINE;m.actuator_biasprm[:,1]=-self.kp;m.actuator_biasprm[:,2]=-self.kd
  options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
  self.policies={n:ort.InferenceSession(str(ROOT/'models/groot_wbc'/f'GR00T-WholeBodyControl-{n}.onnx'),sess_options=options,providers=['CPUExecutionProvider']) for n in ['Balance','Walk']}
  for policy in self.policies.values():assert policy.get_inputs()[0].shape[-1]==516 and policy.get_outputs()[0].shape[-1]==15
  self.velocity=np.zeros(3);self.height=.74;self.rpy=np.zeros(3);self.mode='Balance';self.reset()
 def reset(self,initialize_pose=False):
  m,d=self.env.model,self.env.data
  if initialize_pose:
   d.qpos[self.qa]=self.defaults;d.qvel[self.allva]=0;mujoco.mj_forward(m,d)
   from humanoidbench.ground_support import align_g1_to_floor
   align_g1_to_floor(m,d,self.rootqa)
  self.history=deque([np.zeros(86,np.float32) for _ in range(6)],maxlen=6);self.action=np.zeros(15);self.target=d.qpos[self.allqa].copy();self.target[self.acts[:15]]=self.defaults[:15];self.next_update=float(d.time)
 def set_velocity(self,forward=0.,lateral=0.,yaw=0.):self.velocity[:]=[forward,lateral,yaw]
 def set_upper_targets(self,targets):
  # Mapping by actuator/joint name avoids Dex3 interleaving in the robot model.
  for name,q in targets.items():
   a=self.env.model.actuator(name).id
   if a in self.acts[:15]:raise ValueError('Lower body is controlled by WBC')
   self.target[a]=q
 def update(self):
  m,d=self.env.model,self.env.data
  if d.time+1e-10>=self.next_update:
   obs=np.zeros(86,np.float32);obs[:3]=self.velocity*np.array([2,2,.5]);obs[3]=self.height;obs[4:7]=self.rpy;obs[7:10]=d.qvel[self.rootva+3:self.rootva+6]*.5;obs[10:13]=d.xmat[self.pelvis].reshape(3,3).T@np.array([0,0,-1]);obs[13:42]=d.qpos[self.qa]-self.defaults;obs[42:71]=d.qvel[self.va]*.05;obs[71:]=self.action
   self.history.append(obs);self.mode='Balance' if np.linalg.norm(self.velocity)<=.05 else 'Walk';policy=self.policies[self.mode];self.action=policy.run(None,{policy.get_inputs()[0].name:np.concatenate(self.history)[None]})[0][0]
   if not np.isfinite(self.action).all():raise RuntimeError('Nonfinite WBC action')
   self.target[self.acts[:15]]=self.defaults[:15]+self.action*.25;self.next_update+=.02
  d.ctrl[:]=self.target
 def step(self,nstep=1):
  for _ in range(nstep):self.update();self.env.step()
