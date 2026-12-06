"""Finite-state task controller: WBC navigation plus contact IK manipulation.
Only robot actuator commands are written after reset. Objects stay dynamic.
"""
import math
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from humanoidbench.controllers.groot_wbc import GrootWBC
from .geometry import Geometry
from .evaluator import Evaluator

class TaskController:
 def __init__(self,e,program,record):
  self.e=e;self.m=e.model;self.d=e.data;self.program=program;self.record=record
  self.c=GrootWBC(e);self.g=Geometry(e);self.eval=Evaluator(e,self.g);self.holds={};self.foot_target=None;self.stage_records=[];self.last_record=-1.;self.plan=mujoco.MjData(self.m)
  self.arm={s:np.array([a for a,j in enumerate(self.c.allj) if f'g1_{s}_' in self.m.joint(j).name and any(k in self.m.joint(j).name for k in ['shoulder','elbow','wrist'])]) for s in ['left','right']}
  self.qa=self.c.allqa;self.va=self.c.allva
  self.hand={s:np.array([a for a in range(self.m.nu) if f'{s}_hand_' in self.m.actuator(a).name]) for s in ['left','right']}
  self.palm={};self.safety_failure=None;self.last_ik=0
 def initialize(self):
  # Task-specific robot reset only. Authored props/doors are never rearranged.
  first=self.program['steps'][0];name=first['object'];self.c.reset(initialize_pose=True)
  target=self.g.grasp(name,first.get('handle',False));q=self.c.rootqa
  authored=self.e.task.get('robot_spawn')
  if authored:
   start=np.array(authored['xy']);angle=authored['yaw'];self.approach_reset=start.copy()
  else:
   # Test real robot collision shapes, allowing feet under overhanging tabletops.
   candidates=[];probe=mujoco.MjData(self.m);probe.qpos[:]=self.d.qpos
   for radius in [.48,.58,.68,.78,.88,1.05,1.25,1.5]:
    box_start=len(self.program['steps'])>1 and self.program['steps'][1].get('hand')=='both'
    object_rotation=self.d.xmat[self.m.body(name).id].reshape(3,3);object_yaw=np.arctan2(object_rotation[1,0],object_rotation[0,0])
    angles=object_yaw+np.arange(4)*np.pi/2 if box_start else np.linspace(-np.pi,np.pi,32,endpoint=False)
    for angle0 in angles:
     pos=target[:2]+radius*np.array([np.cos(angle0),np.sin(angle0)])
     if np.any(pos<.2) or np.any(pos>np.array(self.e.size[:2])-.2):continue
     yaw=angle0+np.pi;probe.qpos[q:q+2]=pos;probe.qpos[q+3:q+7]=[np.cos(yaw/2),0,0,np.sin(yaw/2)];mujoco.mj_forward(self.m,probe)
     collision=False
     for contact in probe.contact:
      from humanoidbench.deformable import contact_names
      names=contact_names(self.m,contact)
      if sum(n.startswith('g1_') for n in names)==1 and contact.dist<-.004:
       if any('ankle_roll' in n for n in names) and contact.pos[2]<.08 and abs(contact.frame[2])>.9:continue
       collision=True;break
     if not collision:candidates.append((radius,pos,yaw))
    if candidates:break
   if not candidates:raise RuntimeError('No collision-free robot approach reset found')
   _,start,angle=min(candidates,key=lambda x:np.linalg.norm(x[1]-self.d.xpos[self.c.pelvis,:2]));self.approach_reset=start.copy()
  self.d.qpos[q:q+2]=start;self.d.qpos[q+3:q+7]=[np.cos(angle/2),0,0,np.sin(angle/2)];self.d.qvel[:]=0;mujoco.mj_forward(self.m,self.d);self.c.reset(initialize_pose=True)
  self.initial_qpos=self.d.qpos.copy()
  for s in self.arm:
   mat=self.d.site_xmat[self.m.site('g1_'+s+'_grasp').id].reshape(3,3)
   self.palm[s]=mat@Rotation.from_euler('x',90 if s=='left' else -90,degrees=True).as_matrix()
  names=set()
  for step in self.program['steps']:
   names.add(step['object'])
   if step.get('destination'):names.add(step['destination'])
   names.update(step.get('items',[]))
  self.eval.register(names)
  return {'robot_xy':start.tolist(),'robot_yaw':float(angle),'props_reset':'unchanged authored task initial states','policy':'Blender-authored operation-side spawn' if authored else 'legacy collision-free approach fallback'}
 def fingers(self,side,closed):
  for a in self.hand[side]:
   name=self.m.actuator(a).name;j=self.c.allj[a];lo,hi=self.m.jnt_range[j]
   if not closed:q=0.
   elif 'thumb_0' in name:q=.35
   elif 'thumb_1' in name:q=.55*(1 if side=='left' else -1)
   elif 'thumb_2' in name:q=1.0*(1 if side=='left' else -1)
   else:q=1.0*(-1 if side=='left' else 1)
   self.c.target[a]=np.clip(q,lo+.001,hi-.001)
 def ik(self,side,target,orientation=None,orientation_weight=.05):
  m=self.m;d=self.d;pd=self.plan;pd.qpos[:]=d.qpos;pd.qpos[self.qa]=self.c.target;ids=self.arm[side];site=m.site('g1_'+side+'_grasp').id
  for _ in range(14):
   mujoco.mj_kinematics(m,pd);mujoco.mj_comPos(m,pd);delta=target-pd.site_xpos[site];jp=np.zeros((3,m.nv));jr=np.zeros((3,m.nv));mujoco.mj_jacSite(m,pd,jp,jr,site)
   J=jp[:,self.va[ids]];err=delta
   if orientation is not None:
    rot=Rotation.from_matrix(orientation@pd.site_xmat[site].reshape(3,3).T).as_rotvec();J=np.vstack([J,orientation_weight*jr[:,self.va[ids]]]);err=np.r_[delta,orientation_weight*rot]
   dq=J.T@np.linalg.solve(J@J.T+np.eye(len(err))*.0005,err);pd.qpos[self.qa[ids]]+=np.clip(dq,-.12,.12);pd.qpos[self.qa[ids]]=np.clip(pd.qpos[self.qa[ids]],m.jnt_range[self.c.allj[ids],0]+.01,m.jnt_range[self.c.allj[ids],1]-.01)
   if np.linalg.norm(err)<.008:break
  self.c.target[ids]=pd.qpos[self.qa[ids]]
 def maintain_holds(self):
  rot=self.d.xmat[self.c.pelvis].reshape(3,3);root=self.d.xpos[self.c.pelvis]
  for s,h in self.holds.items():self.ik(s,root+rot@h['offset'],rot@h['rotation']);self.fingers(s,True)
 def remember(self,s,name):
  rot=self.d.xmat[self.c.pelvis].reshape(3,3);site=self.m.site('g1_'+s+'_grasp').id
  self.holds[s]={'object':name,'offset':rot.T@(self.d.site_xpos[site]-self.d.xpos[self.c.pelvis]),'rotation':rot.T@self.d.site_xmat[site].reshape(3,3)}
 def tick(self,stage,ctx,elapsed,action):
  if self.d.time>=self.last_ik:
   self.maintain_holds();action(elapsed);self.last_ik=float(self.d.time)+.04
  self.c.update()
  # Retain upstream torque limits; use bias compensation only on arm joints.
  for ids in self.arm.values():self.d.ctrl[ids]+=self.d.qfrc_bias[self.va[ids]]/self.c.kp[ids]
  if self.foot_target is not None:self.foot_ik()
  self.e.step();mujoco.mj_forward(self.m,self.d)
  root=self.d.xpos[self.c.pelvis];up=self.d.xmat[self.c.pelvis].reshape(3,3)[2,2]
  if not np.isfinite(self.d.qpos).all() or not np.isfinite(self.d.qvel).all():self.safety_failure='nonfinite simulation state'
  elif root[2]<.43 or up<.45:self.safety_failure='robot fell'
  elif any(w.number for w in self.d.warning):self.safety_failure='MuJoCo solver warning'
  if self.d.time-self.last_record>=.0999:
   ok,metrics=self.eval.check(stage,ctx);self.record(stage,metrics);self.last_record=float(self.d.time)
  return self.eval.check(stage,ctx)
 def foot_ik(self):
  # Contact pedal with the left foot via leg IK, with right leg retained under WBC.
  m,d,pd=self.m,self.d,self.plan;pd.qpos[:]=d.qpos;ids=self.c.acts[:6];b=m.body('g1_left_ankle_roll_link').id
  for _ in range(8):
   mujoco.mj_kinematics(m,pd);mujoco.mj_comPos(m,pd);jp=np.zeros((3,m.nv));jr=np.zeros((3,m.nv));mujoco.mj_jacBody(m,pd,jp,jr,b);J=jp[:,self.va[ids]];err=self.foot_target-pd.xpos[b];dq=J.T@np.linalg.solve(J@J.T+np.eye(3)*.003,err);pd.qpos[self.qa[ids]]+=np.clip(dq,-.08,.08)
   pd.qpos[self.qa[ids]]=np.clip(pd.qpos[self.qa[ids]],m.jnt_range[self.c.allj[ids],0]+.01,m.jnt_range[self.c.allj[ids],1]-.01)
  d.ctrl[ids]=pd.qpos[self.qa[ids]]
 def drive(self,goal,look,route=None):
  root=self.d.xpos[self.c.pelvis];rot=self.d.xmat[self.c.pelvis].reshape(3,3);point=goal
  if route:
   while len(route)>1 and np.linalg.norm(route[0]-root[:2])<.22:route.pop(0)
   point=route[0]
  delta=point-root[:2];face=(look[:2]-root[:2]) if np.linalg.norm(goal-root[:2])<.4 else delta
  yaw=math.atan2(rot[1,0],rot[0,0]);error=(math.atan2(face[1],face[0])-yaw+math.pi)%(2*math.pi)-math.pi
  local=rot[:2,:2].T@delta;velocity=np.clip(local*.55,-.16,.16)
  if abs(error)>.65:velocity*=.1
  if np.linalg.norm(goal-root[:2])<.12:velocity[:]=0
  self.c.set_velocity(*velocity,np.clip(error*.8,-.45,.45))
 def execute(self,stage):
  k=stage['kind'];name=stage['object'];hand=stage.get('hand','right');sides=['left','right'] if hand=='both' else [hand];ctx={};start=float(self.d.time);self.c.set_velocity();duration=9.;gate=0.;stable=0.;best=0.;last={};initial_sites={s:self.d.site_xpos[self.m.site('g1_'+s+'_grasp').id].copy() for s in sides}
  def smooth(x):x=np.clip(x,0,1);return x*x*(3-2*x)
  if k=='navigate':
   goal,look=(self.approach_reset.copy(),self.g.grasp(name)) if self.stage_index==0 else self.g.approach(name,self.d.xpos[self.c.pelvis],handle=True);route=self.g.route(self.d.xpos[self.c.pelvis],goal);ctx.update(goal=goal,look=look)
   length=sum(np.linalg.norm(b-a) for a,b in zip(route,route[1:]));duration=min(100.,max(8.,length/.12+8))
   def action(t):self.drive(goal,look,route)
  elif k in ['grasp','hold']:
   center=self.g.grasp(name,stage.get('handle',False));lo,hi=self.g.bounds(name);rot=self.d.xmat[self.c.pelvis].reshape(3,3);width=float(np.abs(rot[:,1])@(hi-lo)/2);duration=9.;gate=5.5 if k=='grasp' else 0.;lift=.18 if center[2]>.4 else .35
   def action(t):
    if k=='hold':return
    self.c.height=.54 if center[2]<.45 else .74;self.c.rpy[1]=.18 if center[2]<.45 else .1
    for s in sides:
     span=width+.14*(1-smooth((t-1.5)/2)) if hand=='both' else 0.
     offset=rot[:,1]*(1 if s=='left' else -1)*span
     top_grasp=hand!='both' and not stage.get('handle') and not stage.get('vertical')
     orientation=self.palm[s]
     if top_grasp:
      x=np.array([0.,0.,-1.]);y=rot[:,1].copy();y[2]=0;y/=np.linalg.norm(y);orientation=np.column_stack([x,y,np.cross(x,y)])
      height=.16*(1-smooth((t-1.5)/1.5))+lift*smooth((t-4.5)/2)
      pos=center+np.array([0,0,height])
      self.ik(s,initial_sites[s]*(1-smooth(t/1.5))+pos*smooth(t/1.5),orientation);self.fingers(s,t>3.2)
     else:
      pos=center+offset+np.array([0,0,lift*smooth((t-3.5)/2)])
      self.ik(s,initial_sites[s]*(1-smooth(t/2))+pos*smooth(t/2),orientation,orientation_weight=.2 if hand=='both' else .05);self.fingers(s,t>2.2)
  elif k in ['place','cargo','contents','upright','magnet','wipe']:
   duration=10.;gate=6.
   if k in ['contents','cargo']:duration=2.;gate=0.
   elif k=='upright':
    lo,hi=self.g.bounds(name);goal=self.g.center(name);goal[2]=self.eval.initial[name]['bottom']+(hi-lo).max()/2+.025
   elif k in ['magnet','wipe']:
    dest=stage['destination'];b=self.m.body(dest).id;rot=self.d.xmat[b].reshape(3,3);goal=self.d.xpos[b]+rot@np.array([0,-.08,.5]);duration=16. if k=='wipe' else 10.;gate=3. if k=='wipe' else 6.
    if k=='wipe':
     goal,rot,wipe_half=self.e.whiteboard.wipe_region(self.d);goal+=rot@np.array([0,-.018,0])
   else:
    a,b=self.g.region(stage['destination'],stage.get('mode','surface'));lo,hi=self.g.bounds(name);goal=(a+b)/2;goal[2]=a[2]+(hi[2]-lo[2])/2+.035
    ctx['goal_region']=[a.tolist(),b.tolist()]
   center=self.g.center(name)
   def action(t):
    if k in ['contents','cargo']:return
    target=goal.copy()
    if k=='wipe':target+=rot@np.array([(wipe_half[0]+.015)*np.sin((t-3)*2),0,wipe_half[2]*np.sin((t-3)*.7)])
    shift=(target-center)*smooth(t/3)
    for s in sides:
     orient=self.palm[s]
     if k=='upright':orient=self.eval.initial[name]['rotation'].T@orient
     self.ik(s,initial_sites[s]+shift,orient)
     release=t>4.5 and k!='wipe';self.fingers(s,not release)
     if release:
      self.holds.pop(s,None)
      if t>5.5:self.ik(s,initial_sites[s]+shift-self.d.xmat[self.c.pelvis].reshape(3,3)[:,0]*.15,orient)
  elif k=='drawer_open':
   b=self.m.body(name).id;j=self.m.body_jntadr[b];handle=self.g.grasp(name,True);axis=self.d.xaxis[j].copy();gate=4.;duration=10.
   def action(t):
    target=handle+axis*.28*smooth((t-2.5)/3);side=sides[0]
    self.ik(side,initial_sites[side]*(1-smooth(t/2))+target*smooth(t/2),self.palm[side]);self.fingers(side,t>2)
  elif k=='extract_hold':
   duration=3.
   def action(t):pass
  elif k=='scan':
   from humanoidbench.benchmark_extensions import BarcodeRead
   goal=self.e.task['goals']['barcode_scan'];ctx['barcode_sensor']=BarcodeRead();duration=12.;gate=0. if goal.get('completion_policy')=='optical_hit' else 3.
   prepare_grasp=goal.get('completion_policy')=='optical_hit' and stage.get('prepare_grasp',False)
   aim={}
   def prepare_aim(t):
    # Capture the real hand/scanner relationship after the pickup attempt.
    box=self.m.body(goal['box']).id;br=self.d.xmat[box].reshape(3,3);normal=br@np.array(goal['barcode_normal']);label=self.d.xpos[box]+br@np.array(goal['barcode_center'])
    scanner=self.m.body(name).id;sr=self.d.xmat[scanner].reshape(3,3);axis=sr@np.array(goal['optical_axis'])
    site_id=self.m.site('g1_'+sides[0]+'_grasp').id;site=self.d.site_xpos[site_id].copy()
    hand_rotation=self.d.site_xmat[site_id].reshape(3,3).copy() if prepare_grasp else self.palm[sides[0]]
    desired=Rotation.align_vectors(np.array([-normal]),np.array([axis]))[0].as_matrix();relative=site-self.d.xpos[scanner]
    body_goal=label+normal*.20-desired@sr@np.array(goal['optical_origin'])
    aim.update(start=t,site=site,hand_goal=body_goal+desired@relative,orientation=desired@hand_rotation)
   if prepare_grasp:
    center=self.g.grasp(name,True);lift=.18 if center[2]>.4 else .35;duration=18.
   else:prepare_aim(0.)
   def action(t):
    side=sides[0]
    if prepare_grasp and t<5.5:
     # Physical pickup commands only; lift/contact success never gates scanning.
     self.c.height=.54 if center[2]<.45 else .74;self.c.rpy[1]=.18 if center[2]<.45 else .1
     pos=center+np.array([0,0,lift*smooth((t-3.5)/2)])
     self.ik(side,initial_sites[side]*(1-smooth(t/2))+pos*smooth(t/2),self.palm[side]);self.fingers(side,t>2.2)
     return
    if not aim:prepare_aim(t)
    a=smooth((t-aim['start'])/3);self.ik(side,aim['site']*(1-a)+aim['hand_goal']*a,aim['orientation']);self.fingers(side,True)
  elif k=='open':
   b=self.m.body(name).id;j=self.m.body_jntadr[b];ctx['initial_joint']=float(self.d.qpos[self.m.jnt_qposadr[j]]);handle=self.g.grasp(name,True);axis=self.d.xaxis[j].copy();anchor=self.d.xanchor[j].copy();sign=1 if self.m.jnt_range[j,1]>abs(self.m.jnt_range[j,0]) else -1;gate=4.;duration=10.
   def action(t):
    delta=Rotation.from_rotvec(axis*sign*.95*smooth((t-2.5)/3)).as_matrix();p=anchor+delta@(handle-anchor);s=sides[0];self.ik(s,initial_sites[s]*(1-smooth(t/2))+p*smooth(t/2),self.palm[s]);self.fingers(s,t>2)
  elif k=='push':
   center=self.g.center(name);body_rotation=self.d.xmat[self.m.body(name).id].reshape(3,3);goal=center[:2]-body_rotation[:2,0] if name in ['F05','F06'] else center[:2]+np.array([0,1.])
   if stage.get('goal_xy') is not None:goal=np.asarray(stage['goal_xy'],dtype=float)
   elif stage.get('destination'):goal=self.g.approach(stage['destination'],center)[0]
   ctx.update(goal=goal,start_center=center.copy());direction=goal-center[:2];direction/=max(np.linalg.norm(direction),1e-9);handle=self.g.grasp(name,True);duration=min(100.,max(15.,np.linalg.norm(goal-center[:2])/.1+8));gate=4.
   stop_radius=(.5*self.e.task['goals']['r10_cart']['dock_radius_m']
                if (self.e.task or {}).get('id')=='R10' else .16)
   def action(t):
    pos=self.g.grasp(name,True);rot=self.d.xmat[self.c.pelvis].reshape(3,3)
    for s,sign in [('left',1),('right',-1)]:self.ik(s,pos+rot[:,1]*sign*.14,self.palm[s]);self.fingers(s,t>2)
    remaining=np.linalg.norm(self.g.center(name)[:2]-goal)
    if t>3 and remaining>stop_radius:
     v=rot[:2,:2].T@direction*.12;self.c.set_velocity(*v,0.)
    else:self.c.set_velocity()
  elif k=='cross':
   center=self.eval.initial[name]['center'][:2];root=self.d.xpos[self.c.pelvis,:2];normal=center-root;normal/=max(np.linalg.norm(normal),1e-6);goal=center+normal*.8;ctx.update(goal=goal,door_center=center,normal=normal);duration=25.
   def action(t):self.drive(goal,np.r_[goal,1.])
  elif k=='pedal':
   goal=self.g.center(name)+np.array([0,0,.055]);duration=8.;gate=3.
   def action(t):self.foot_target=goal;self.c.height=.65
  elif k=='pedal_release':
   duration=5.
   def action(t):self.foot_target=None;self.c.height=.74
  else:raise ValueError('Unimplemented action '+k)
  # Persist resolved goals for reproducibility, not as proof of success.
  serial=lambda v:v.tolist() if isinstance(v,np.ndarray) else v
  stage_result={'stage':stage,'started_at':start,'context':{key:serial(v) for key,v in ctx.items() if key!='barcode_sensor'},'status':'RUNNING'}
  optical_hit=k=='scan' and self.e.task['goals']['barcode_scan'].get('completion_policy')=='optical_hit'
  required=0. if optical_hit else float(stage.get('required_stable_seconds',.6 if k in ['navigate','open','cross','pedal'] else 1.))
  completed=False
  if optical_hit:
   # A valid initial hit counts before any command or physics step can move it.
   completed,last=self.eval.check(stage,ctx)
  while not completed and self.d.time-start<duration:
   t=float(self.d.time-start);ok,last=self.tick(stage,ctx,t,action)
   stable=stable+self.m.opt.timestep if ok and t>=gate else 0.;best=max(best,stable)
   if self.safety_failure:break
   completed=bool(ok and t>=gate and stable>=required)
   if completed:
    if k=='grasp':
     for s in sides:self.remember(s,name)
    break
  success=completed and not self.safety_failure
  stage_result.update(status='PASS' if success else 'FAIL',ended_at=float(self.d.time),stable_seconds=best,required_stable_seconds=required,metrics=last,reason=None if success else self.safety_failure or 'stage timeout: physical completion predicate not satisfied')
  self.c.set_velocity();self.stage_records.append(stage_result)
  return success
 def run(self):
  for i,stage in enumerate(self.program['steps']):
   self.stage_index=i
   try:passed=self.execute(stage)
   except Exception as exc:
    passed=False;self.stage_records.append({'stage':stage,'status':'ERROR','reason':f'{type(exc).__name__}: {exc}','ended_at':float(self.d.time)})
   if not passed:
    for remaining in self.program['steps'][i+1:]:self.stage_records.append({'stage':remaining,'status':'SKIPPED','reason':'earlier stage failed; precondition not met'})
    return False
  return True
