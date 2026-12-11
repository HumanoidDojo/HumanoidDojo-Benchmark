"""S03 ordered, read-only physical predicates; state machine also accepts sealed facts."""
from copy import deepcopy
import hashlib
import json
import math
from collections import deque
import mujoco
import numpy as np
from scipy.spatial import ConvexHull

VERSION='s03_three_stage_dk_v4_early_termination_20261202'
CONFIG={
 'version':VERSION,'phase_difficulty':[2,3,3],'phase_importance':[2,2,3],
 'grasp_force_n':.005,'handle_force_fraction':.5,'grasp_hold_s':.5,
 'dropout_max_s':.010,'dropout_distance_m':.001,
 'approach_edge_distance_m':[-.20,.80],'approach_heading_deg':45.,'approach_hold_s':.3,
 'geometry_tolerance_m':.008,'pan_half_width_m':.0725,'pan_rear_m':.128,
 'front_contact_window_s':.4,'entry_height_max_m':.06,
 'stable_s':.5,'stable_speed_measure':'hold_window_time_weighted_rms',
 'support_dropout_max_s':.100,'support_distance_m':.001,'control_dropout_max_s':.300,'control_pose_translation_m':.005,'control_pose_rotation_rad':.15,'control_hand_shape_rad':.15,
 'approach_lateral_margin_m':.25,'containment':'full_collision_mesh_in_floor_convex_hull','relative_speed_max_m_s':.05,'support_force_n':1e-5,
 'max_control_steps':9000,'control_hz':50,
 'termination':{'torso_tilt_deg':60.,'pelvis_min_ground_height_m':.45,
                'ground_geom_names':['floor'],'drop_min_normal_force_n':.005},
}
CONFIG_SHA256=hashlib.sha256(json.dumps(CONFIG,sort_keys=True,separators=(',',':')).encode()).hexdigest()
OBJECTS={'pan':'cleaning_dustpan','brush':'cleaning_brush','ball':'sweep_ball'}
NAMES=['双手拿起簸箕与扫帚','携工具到白桌并面向工作区','刷毛扫入簸箕并稳定保持0.5秒']

def hand_side(name):
 for side in ('left','right'):
  if name.startswith((side+'_finger',side+'_palm','g1_'+side+'_hand_')):return side
 return None

class SweepObserver:
 def __init__(self,model,data):
  self.m,self.d=model,data
  self.ids={k:model.body(v).id for k,v in OBJECTS.items()}
  self.body_names=[model.body(i).name or '' for i in range(model.nbody)]
  self.geom_names=[model.geom(i).name or '' for i in range(model.ngeom)]
  self.hands={i for i,n in enumerate(self.body_names) if hand_side(n)}
  self.sides={i:hand_side(self.body_names[i]) for i in self.hands}
  self.pelvis=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'g1_pelvis')
  self.torso=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'g1_torso_link')
  self.ground_geoms={g for g,n in enumerate(self.geom_names) if n in CONFIG['termination']['ground_geom_names']}
  self.object_kind={}
  for b in range(model.nbody):
   ancestor=b
   while ancestor:
    match=next((k for k,v in self.ids.items() if v==ancestor),None)
    if match:self.object_kind[b]=match;break
    ancestor=int(model.body_parentid[ancestor])
  self.hand_geoms={s:[g for g in range(model.ngeom) if self.sides.get(int(model.geom_bodyid[g]))==s and (model.geom_contype[g] or model.geom_conaffinity[g])] for s in ('left','right')}
  self.handle_geoms={k:[g for g,n in enumerate(self.geom_names) if n.startswith(prefix)] for k,prefix in [('pan','pan_handle_'),('brush','brush_handle_')]}
  nr=model.numeric('sweep_object_radius');self.ball_radius=float(nr.data[0])
  self.table_bounds=np.array(model.numeric('sweep_table_bounds').data)
  self.palms={s:mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,s+'_palm_link') for s in ('left','right')}
  self.hand_qpos={s:[int(model.jnt_qposadr[j]) for j in range(model.njnt) if self.sides.get(int(model.jnt_bodyid[j]))==s and model.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE,mujoco.mjtJoint.mjJNT_SLIDE)] for s in ('left','right')}
  self.ball_geom=model.geom('ball_collision').id
  self.floor_geoms=[g for g,n in enumerate(self.geom_names) if n.startswith('pan_floor_')]
  def vertices(g):
   mid=int(model.geom_dataid[g]);v=model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid]+model.mesh_vertnum[mid]]
   R=np.empty(9);mujoco.mju_quat2Mat(R,model.geom_quat[g])
   return v@R.reshape(3,3).T+model.geom_pos[g]
  self.ball_vertices=vertices(self.ball_geom)
  floor_vertices=np.concatenate([vertices(g) for g in self.floor_geoms])
  self.floor_equations=ConvexHull(floor_vertices[:,:2]).equations
  self.floor_half_width=float(np.max(np.abs(floor_vertices[:,0])))
  self.start()

 def start(self):
  self.start_time=self.last_time=float(self.d.time)
  self.completed=[False]*3;self.completed_at=[None]*3;self.events=[];self.failure=None
  self.unavailable=[] if self.pelvis>=0 and self.torso>=0 else ['robot_body_missing']
  self.hold=[0.,0.,0.];self.maximum_hold=[0.,0.,0.];self.gap=0.;self.previous_grip=False;self.stable_gap=0.;self.previous_stable=False;self.control_last={'pan':-math.inf,'brush':-math.inf};self.approach_gap=0.;self.previous_approach=False;self.last_floor=-math.inf;self.local_history=deque();self.stable_window=deque();self.window_energy=0.;self.window_duration=0.
  self.last_tool_pairs={'pan':set(),'brush':set()};self.last_floor_pairs=set();self.control_reference={};self.measure_contact_last={'pan':-math.inf,'brush':-math.inf}
  self.work_target=self.d.xpos[self.ids['ball'],:2].copy() if hasattr(self,'ids') else np.array([3.32,1.94])
  self.previous=None;self.front_seen=False;self.swept=False;self.last_push=-math.inf
  self.details={};self.contact_rows=[];self.sealed=False;self.failure_evidence=None

 def _velocity(self,bid,point):
  v=np.zeros(6);mujoco.mj_objectVelocity(self.m,self.d,mujoco.mjtObj.mjOBJ_BODY,bid,v,0)
  return v[3:]+np.cross(v[:3],np.asarray(point)-self.d.xipos[bid])

 def measure_termination(self,contact_rows=None):
  """Read loaded contacts with the actual world floor, never pan/table surfaces."""
  m,d=self.m,self.d
  if not self.ground_geoms or min(self.pelvis,self.torso)<0:
   return dict(available=False,missing='ground_or_robot_geometry_missing')
  ground=min(self.ground_geoms)
  ground_z=float(d.geom_xpos[ground,2])
  tilt=math.degrees(math.acos(float(np.clip(d.xmat[self.torso].reshape(3,3)[2,2],-1,1))))
  contacts=[]
  if contact_rows is None:
   contact_rows=[]
   for ci,c in enumerate(d.contact):
    g0,g1=map(int,c.geom)
    if c.efc_address<0 or not ({g0,g1}&self.ground_geoms):continue
    force=np.zeros(6);mujoco.mj_contactForce(m,d,ci,force)
    contact_rows.append((g0,g1,int(m.geom_bodyid[g0]),int(m.geom_bodyid[g1]),None,None,None,float(force[0])))
  for g0,g1,b0,b1,_,_,_,force in contact_rows:
   if force<=CONFIG['termination']['drop_min_normal_force_n']:continue
   for g,other_g,b in ((g0,g1,b0),(g1,g0,b1)):
    kind=self.object_kind.get(b)
    if kind is not None and other_g in self.ground_geoms:
     contacts.append(dict(kind=kind,body=self.body_names[b],object_geom=self.geom_names[g],
                          ground_geom=self.geom_names[other_g],normal_force_n=force))
  return dict(available=True,torso_tilt_deg=tilt,pelvis_ground_height_m=float(d.xpos[self.pelvis,2])-ground_z,
              ground_geom=self.geom_names[ground],ground_contacts=contacts)

 def _check_termination(self,f):
  evidence=f.get('termination')
  if not evidence or not evidence.get('available'):
   if 'termination_evidence_missing' not in self.unavailable:self.unavailable.append('termination_evidence_missing')
   return False
  cfg=CONFIG['termination'];reasons=[]
  if evidence['torso_tilt_deg']>=cfg['torso_tilt_deg']-1e-10 or evidence['pelvis_ground_height_m']<cfg['pelvis_min_ground_height_m']:
   reasons.append('robot_balance_lost')
  for kind in ('brush','pan','ball'):
   if any(c['kind']==kind and c['ground_geom'] in cfg['ground_geom_names'] and c['normal_force_n']>cfg['drop_min_normal_force_n'] for c in evidence['ground_contacts']):
    reasons.append({'brush':'brush_dropped_on_ground','pan':'dustpan_dropped_on_ground','ball':'ball_dropped_on_ground'}[kind])
  if not reasons:return False
  self.failure=reasons[0]
  self.failure_evidence=dict(reason=self.failure,all_reasons=reasons,sim_time=f['time'],
                            elapsed_s=f['time']-self.start_time,evidence=deepcopy(evidence))
  self.details=dict(f,termination=deepcopy(self.failure_evidence))
  return True

 def measure(self):
  m,d=self.m,self.d;hand={k:{s:0. for s in ('left','right')} for k in ('pan','brush')}
  handle={k:0. for k in hand};external={k:0. for k in hand};floor=0.;bristle=0.;hand_ball=0.
  rows=[];tool_pairs={'pan':set(),'brush':set()};floor_pairs=set()
  for ci,c in enumerate(d.contact):
   if c.efc_address<0:continue
   g0,g1=map(int,c.geom);b0,b1=map(int,m.geom_bodyid[[g0,g1]])
   force=np.zeros(6);mujoco.mj_contactForce(m,d,ci,force)
   if force[0]<=1e-8:continue
   world=c.frame.reshape(3,3).T@force[:3]
   rows.append((g0,g1,b0,b1,np.array(c.pos),np.array(c.frame[:3]),world,float(force[0])))
   for g,other_g,b,other,sign in [(g0,g1,b0,b1,-1),(g1,g0,b1,b0,1)]:
    for kind,side in [('pan','left'),('brush','right')]:
     if b!=self.ids[kind]:continue
     s=self.sides.get(other)
     if s:
      hand[kind][s]+=float(force[0])
      if s==side:tool_pairs[kind].add((g,other_g))
      if s==side and g in self.handle_geoms[kind]:handle[kind]+=float(force[0])
     elif other not in self.ids.values():external[kind]+=max(0.,float(sign*world[2]))
    if b==self.ids['ball']:
     if other in self.hands:hand_ball+=float(force[0])
     if other==self.ids['pan'] and self.geom_names[other_g].startswith('pan_floor_'):
      floor+=max(0.,float(sign*world[2]));floor_pairs.add((g,other_g))
     if other==self.ids['brush'] and self.geom_names[other_g].startswith('bristle_contact_'):bristle+=float(force[0])
  self.contact_rows=rows
  control_near={};control_relation={}
  for kind,side in [('pan','left'),('brush','right')]:
   palm=self.palms[side];R=d.xmat[palm].reshape(3,3);obj=self.ids[kind]
   reference=(R.T@(d.xpos[obj]-d.xpos[palm]),R.T@d.xmat[obj].reshape(3,3),d.qpos[self.hand_qpos[side]].copy())
   real_control=hand[kind][side]>CONFIG['grasp_force_n'] and hand[kind][side]>=CONFIG['handle_force_fraction']*sum(hand[kind].values())
   if real_control:self.control_reference[kind]=reference;self.measure_contact_last[kind]=float(d.time)
   old=self.control_reference.get(kind)
   control_relation[kind]=dict(translation_m=float(np.linalg.norm(reference[0]-old[0])) if old else 1.,
    rotation_rad=float(np.arccos(np.clip((np.trace(reference[1]@old[1].T)-1)/2,-1,1))) if old else math.pi,
    hand_shape_rad=float(np.max(np.abs(reference[2]-old[2]),initial=0.)) if old else math.pi)
   if tool_pairs[kind]:self.last_tool_pairs[kind]=tool_pairs[kind];control_near[kind]=0.
   elif float(d.time)-self.measure_contact_last[kind]<=CONFIG['control_dropout_max_s']+.002:
    control_near[kind]=min((mujoco.mj_geomDistance(m,d,a,b,.003,None) for a,b in self.last_tool_pairs[kind]),default=1.)
   else:control_near[kind]=1.
  if floor_pairs:self.last_floor_pairs=floor_pairs
  floor_distance=0. if floor>CONFIG['support_force_n'] else 1.
  if floor_distance and float(d.time)-self.last_floor<=CONFIG['support_dropout_max_s']+.002:
   floor_distance=min((mujoco.mj_geomDistance(m,d,a,b,.003,None) for a,b in self.last_floor_pairs),default=1.)
  grips={k:handle[k]>CONFIG['grasp_force_n'] and handle[k]>=CONFIG['handle_force_fraction']*sum(hand[k].values()) for k in hand}
  near={k:0. if grips[k] else 1. for k in hand}
  # Distance queried only during an actual short contact dropout.
  if self.previous_grip or self.gap:
   for kind,side in [('pan','left'),('brush','right')]:
    if grips[kind]:continue
    near[kind]=min((mujoco.mj_geomDistance(m,d,a,b,.002,None) for a in self.handle_geoms[kind] for b in self.hand_geoms[side]),default=1.)
  pan,ball=self.ids['pan'],self.ids['ball'];p=d.xpos[ball];R=d.xmat[pan].reshape(3,3)
  local=R.T@(p-d.xpos[pan]);relative_v=R.T@(self._velocity(ball,p)-self._velocity(pan,p))
  xmin,xmax,ymin,ymax,height=self.table_bounds
  pelvis=d.xpos[self.pelvis] if self.pelvis>=0 else np.zeros(3)
  forward=d.xmat[self.torso].reshape(3,3)[:2,0] if self.torso>=0 else np.zeros(2)
  target=self.work_target-pelvis[:2]
  heading=math.degrees(math.acos(float(np.clip(np.dot(forward,target)/max(1e-12,np.linalg.norm(forward)*np.linalg.norm(target)),-1,1))))
  ball_local_vertices=(self.ball_vertices@d.xmat[ball].reshape(3,3).T+p-d.xpos[pan])@R
  violation=float(np.max(ball_local_vertices[:,:2]@self.floor_equations[:,:2].T+self.floor_equations[:,2]))
  ball_v=self._velocity(ball,p)
  return dict(time=float(d.time),termination=self.measure_termination(rows),control_near_distance=control_near,control_relation=control_relation,floor_distance_m=float(floor_distance),
   containment_violation_m=violation,ball_min_local=ball_local_vertices.min(0).tolist(),ball_max_local=ball_local_vertices.max(0).tolist(),
   floor_half_width_m=self.floor_half_width,ball_world_velocity=ball_v.tolist(),work_target_xy=self.work_target.tolist(),grips=grips,handle_force=handle,hand_force=hand,external_support=external,
   near_distance=near,ball_local=local.tolist(),ball_world=p.tolist(),relative_velocity=relative_v.tolist(),
   relative_speed=float(np.linalg.norm(relative_v)),floor_support_force=floor,bristle_force=bristle,
   hand_ball_force=hand_ball,pelvis=pelvis.tolist(),edge_distance=float(xmin-pelvis[0]),heading_deg=heading,
   at_table_y=bool(ymin<=pelvis[1]<=ymax),ball_radius=self.ball_radius,table_bounds=self.table_bounds.tolist())

 def update(self):
  self.last_facts=self.measure()
  return self.observe(self.last_facts)

 def observe(self,f):
  if self.sealed or self.failure:return self.status()
  t=f['time'];dt=t-self.last_time
  if dt<0:raise ValueError('Simulation time reversed; reset observer')
  if dt==0:return self.status()
  if self._check_termination(f):
   self.last_time=t
   return self.status()
  if dt>.05:self.hold=[0.,0.,0.];self.previous=None;self.front_seen=False;self.last_push=-math.inf
  cfg=CONFIG
  hand_control={k:f['hand_force'][k][side]>.005 and f['hand_force'][k][side]>=.5*sum(f['hand_force'][k].values()) for k,side in [('pan','left'),('brush','right')]}
  for k,v in hand_control.items():
   if v:self.control_last[k]=t
  controlled=all(hand_control[k] or (t-self.control_last[k]<=cfg['control_dropout_max_s']+1e-9 and f.get('control_near_distance',{}).get(k,1.)<=cfg['dropout_distance_m'] and sum(f['hand_force'][k].values())<=cfg['grasp_force_n'] and f.get('control_relation',{}).get(k,{}).get('translation_m',1.)<=cfg['control_pose_translation_m'] and f.get('control_relation',{}).get(k,{}).get('rotation_rad',math.pi)<=cfg['control_pose_rotation_rad'] and f.get('control_relation',{}).get(k,{}).get('hand_shape_rad',math.pi)<=cfg['control_hand_shape_rad']) for k in ('pan','brush'))
  both=all(f['grips'].values());external=max(f['external_support'].values())>cfg['support_force_n']
  grip=both and not external
  near=all(v<=cfg['dropout_distance_m'] for v in f['near_distance'].values())
  primary=all(f['handle_force'][k]>=cfg['handle_force_fraction']*sum(f['hand_force'][k].values()) for k in ('pan','brush'))
  if grip:
   if self.previous_grip and dt<=.05:self.hold[0]+=dt
   self.gap=0.
  elif self.hold[0]>0 and near and not external and primary and self.gap+dt<=cfg['dropout_max_s']+1e-9:self.gap+=dt
  else:self.hold[0]=0.;self.gap=0.
  self.previous_grip=grip
  approach=controlled and cfg['approach_edge_distance_m'][0]<=f['edge_distance']<=cfg['approach_edge_distance_m'][1] and f['table_bounds'][2]-cfg['approach_lateral_margin_m']<=f['pelvis'][1]<=f['table_bounds'][3]+cfg['approach_lateral_margin_m'] and f['heading_deg']<=cfg['approach_heading_deg']
  if self.completed[0] and approach and dt<=.05:
   if all(hand_control.values()) and (self.previous_approach or not self.approach_gap):self.hold[1]+=dt
   self.approach_gap=0. if all(hand_control.values()) else self.approach_gap+dt
  else:self.hold[1]=0.;self.approach_gap=0.
  self.previous_approach=all(hand_control.values()) and approach
  local=np.array(f['ball_local']);r=f['ball_radius'];tol=cfg['geometry_tolerance_m']
  self.local_history.append((t,local.copy()))
  while len(self.local_history)>1 and self.local_history[1][0]<=t-.020+1e-9:self.local_history.popleft()
  elapsed=t-self.local_history[0][0]
  stable_speed=float(np.linalg.norm(local-self.local_history[0][1])/elapsed) if elapsed>=.0199 else math.inf
  inside=bool(abs(local[0])+r<=cfg['pan_half_width_m']+tol and local[1]-r>=-tol and local[1]+r<=cfg['pan_rear_m']+tol and math.hypot(max(0.,abs(local[0])-.0355),max(0.,local[1]-.091))+r<=.037+tol)
  if 'containment_violation_m' in f:inside=f['containment_violation_m']<=tol
  raw_floor=f['floor_support_force']>cfg['support_force_n']
  if raw_floor:self.last_floor=t
  floor=bool(raw_floor or (t-self.last_floor<=cfg['support_dropout_max_s']+1e-9 and f.get('floor_distance_m',1.)<=cfg['support_distance_m']))
  continuous=self.previous is not None and dt<=.05 and np.linalg.norm(np.array(f['ball_world'])-self.previous['ball_world'])<.025
  if self.completed[1] and controlled:
   if local[1]<-r:self.front_seen=True
   if f['bristle_force']>1e-5 and np.linalg.norm(f.get('ball_world_velocity',f['relative_velocity']))>.001:self.last_push=t
   crossed=self.previous is not None and self.previous['ball_local'][1]<r<=local[1]
   if self.front_seen and -r-tol<=local[1]<=r+tol and continuous and abs(local[0])+r<=f.get('floor_half_width_m',cfg['pan_half_width_m'])+tol and -tol<=local[2]-r<=cfg['entry_height_max_m'] and t-self.last_push<=cfg['front_contact_window_s']:
    self.swept=True
  if self.swept and local[1]<-r:self.swept=False;self.front_seen=True
  xmin,xmax,ymin,ymax,height=f['table_bounds'];p=f['ball_world']
  off=not(xmin-.02<=p[0]<=xmax+.02 and ymin-.02<=p[1]<=ymax+.02)
  if f['hand_ball_force']>1e-5:self.failure=self.failure or 'direct_hand_ball_contact'
  if (p[2]<height-.08 or off) and not (inside and floor):self.failure=self.failure or 'ball_left_table'
  ready=self.completed[1] and self.swept and controlled and inside and floor and continuous and not self.failure
  if ready:
   energy=dt*f['relative_speed']**2
   self.stable_window.append((t,dt,energy));self.window_energy+=energy;self.window_duration+=dt
   while self.stable_window and self.stable_window[0][0]<=t-cfg['stable_s']+1e-9:
    _,old_dt,old_energy=self.stable_window.popleft();self.window_energy-=old_energy;self.window_duration-=old_dt
   self.hold[2]+=dt
  else:self.stable_window.clear();self.hold[2]=0.;self.window_energy=0.;self.window_duration=0.
  stable_speed=math.sqrt(max(0.,self.window_energy)/self.window_duration) if self.window_duration>0 else math.inf
  self.maximum_hold=[max(a,b) for a,b in zip(self.maximum_hold,self.hold)]
  self.details=dict(f,grasp_ready=grip,approach_ready=approach,controlled=bool(controlled),hand_control=hand_control,ball_inside=inside,pan_floor_support=floor,
   stable_speed_m_s=stable_speed if math.isfinite(stable_speed) else None,stable_ready=bool(ready),valid_front_sweep=self.swept,front_seen=self.front_seen,
   left_hand_control=hand_control['pan'],right_hand_control=hand_control['brush'],
   hold_s=list(self.hold),maximum_hold_s=list(self.maximum_hold))
  for i,limit in enumerate((cfg['grasp_hold_s'],cfg['approach_hold_s'],cfg['stable_s'])):
   if not self.completed[i] and all(self.completed[:i]) and self.hold[i]+1e-9>=limit and not self.failure and (i!=2 or stable_speed<=cfg['relative_speed_max_m_s']):
    self.completed[i]=True;self.completed_at[i]=t-self.start_time
    self.events.append(dict(stage=i+1,elapsed_s=t-self.start_time,evidence=deepcopy(self.details)))
    break
  self.last_time=t;self.previous=deepcopy(f)
  return dict(success=all(self.completed) and not self.failure and not self.unavailable,failure=self.failure,unavailable=self.unavailable)

 def status(self):
  products=[d*k for d,k in zip(CONFIG['phase_difficulty'],CONFIG['phase_importance'])]
  phases=[dict(id=f'S03-0{i+1}',name=NAMES[i],difficulty=CONFIG['phase_difficulty'][i],importance=CONFIG['phase_importance'][i],
   budget=100.*products[i]/sum(products),complete=self.completed[i],completed_at_s=self.completed_at[i]) for i in range(3)]
  return dict(task='S03',scoring_condition_version=VERSION,config_sha256=CONFIG_SHA256,phases=phases,
   completion_score=sum(p['budget'] for p in phases if p['complete']),events=deepcopy(self.events),
   success=all(self.completed) and not self.failure and not self.unavailable,failure=self.failure,unavailable=self.unavailable,
   failure_evidence=deepcopy(self.failure_evidence),details=deepcopy(self.details),acquired_correct_tools=self.completed[0],valid_front_sweep=self.swept,stable_duration_s=self.hold[2])
