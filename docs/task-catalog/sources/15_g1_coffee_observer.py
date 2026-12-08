"""Read-only Coffee three-stage observer. Geometry comes from archived colliders."""
from copy import deepcopy
import hashlib
import json
import math
import re
import mujoco
import numpy as np
from scipy.spatial import ConvexHull
PHASES = ("S04-01", "S04-02", "S04-03")

VERSION = 's04-three-stage-dk-1x2-3x3-2x3-20261203'
CONFIG = dict(version=VERSION, target='sugar_cube_01', stage_budgets=[100*2/17,100*9/17,100*6/17], stage_ratings=[{'d':1,'k':2},{'d':3,'k':3},{'d':2,'k':3}],
    approach=dict(distance_m=[.10,.90], lateral_margin_m=.40, heading_deg=60., hold_s=.10),
    grasp=dict(hold_s=.50, min_force_N=.0001, min_weight_fraction=.01,
               model='sustained_hand_support', allow_palm=True, allow_all_fingers=True,
               require_named_finger_pair=False,
               check_lift_height=False, contact_dropout_s=0.),
    placement=dict(geometry_tolerance_m=.002, min_support_force_N=.0001,
                   support_normal_up_min=.5, hold_s=0., check_velocity=False, check_orientation=False),
    early_termination=dict(
        balance=dict(pelvis_tilt_deg=60., min_pelvis_height_m=.45, pose_hold_s=.20,
                     nonfoot_ground_force_N=5., ground_hold_s=.10),
        sugar_drop=dict(min_upward_force_N=.0001, min_weight_fraction=.01,
                        support_normal_up_min=.5, hold_s=0., require_released=True),
        mug_tipped=dict(tilt_deg=80., hold_s=.10),
        priority=['robot_lost_balance','sugar_dropped_ground','sugar_dropped_table','mug_tipped_over']),
    max_observation_gap_s=.05)
CONFIG_SHA256 = hashlib.sha256(json.dumps(CONFIG,sort_keys=True).encode()).hexdigest()
STAGE_NAMES = ('到达咖啡操作区并面向糖碗与杯子', '手部有效持握方糖、脱离环境支撑并连续保持0.5秒',
               '方糖完整入杯、杯底支撑且双手松开')

class CoffeeObserver:
    def __init__(self,m,d,candidates=('sugar_cube_01',)):
        if tuple(candidates)!=(CONFIG['target'],): raise ValueError('Coffee requires sugar_cube_01')
        self.m,self.d=m,d
        def body(n): return mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,n)
        def geom(n): return mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,n)
        self.target=body(CONFIG['target']); self.mug=body('white_mug'); self.bowl=body('sugar_bowl')
        self.pelvis=body('g1_pelvis'); self.torso=body('g1_torso_link')
        self.cube=geom('sugar_collision_01'); self.bottom=geom('mug_bottom'); self.worktop=geom('back_worktop')
        self.floor=geom('floor')
        self.body_names=[m.body(i).name or '' for i in range(m.nbody)]
        self.geom_names=[m.geom(i).name or '' for i in range(m.ngeom)]
        self.hands=set(); self.hand_parts={}
        for i,n in enumerate(self.body_names):
            match=re.match(r'^(left|right)_(finger\d+)(?:_|$)',n)
            if match: self.hand_parts[i]=match.groups()
            elif n in ('left_palm_link','right_palm_link'):self.hand_parts[i]=(n.split('_')[0],'palm')
            elif int(m.body_parentid[i]) in self.hands:self.hand_parts[i]=self.hand_parts[int(m.body_parentid[i])]
            if i in self.hand_parts:self.hands.add(i)
        self.required={'target':self.target,'mug':self.mug,'bowl':self.bowl,'pelvis':self.pelvis,
                       'torso':self.torso,'cube':self.cube,'bottom':self.bottom,'worktop':self.worktop,'floor':self.floor}
        self.robot_bodies=set();self.foot_bodies=set()
        for i,n in enumerate(self.body_names):
            parent=int(m.body_parentid[i])
            if i==self.pelvis or (i and parent in self.robot_bodies):self.robot_bodies.add(i)
            if n in ('g1_left_ankle_roll_link','g1_right_ankle_roll_link') or (i and parent in self.foot_bodies):self.foot_bodies.add(i)
        self.table_geoms={i for i,n in enumerate(self.geom_names)
                          if n in ('back_worktop','table_surface') or n.startswith('standing_table_top_')}
        self.geometry_errors=[]; self.planes=[]; self.z_bottom=self.z_rim=None
        if all(i>=0 for i in self.required.values()):
            if m.geom_type[self.cube]!=mujoco.mjtGeom.mjGEOM_BOX:self.geometry_errors.append('cube must be box')
            if m.geom_type[self.bottom]!=mujoco.mjtGeom.mjGEOM_CYLINDER:self.geometry_errors.append('mug bottom must be cylinder')
            if m.geom_type[self.worktop]!=mujoco.mjtGeom.mjGEOM_BOX:self.geometry_errors.append('worktop must be box')
            if m.geom_type[self.floor]!=mujoco.mjtGeom.mjGEOM_PLANE:self.geometry_errors.append('floor must be plane')
            self._cavity()
        self.start()

    def _cavity(self):
        rims=[]
        for g,n in enumerate(self.geom_names):
            if not n.startswith('mug_wall_') or self.m.geom_bodyid[g]!=self.mug:continue
            if self.m.geom_type[g]!=mujoco.mjtGeom.mjGEOM_MESH:
                self.geometry_errors.append('unsupported wall '+n);continue
            mi=self.m.geom_dataid[g];a=self.m.mesh_vertadr[mi];b=a+self.m.mesh_vertnum[mi]
            R=np.empty(9);mujoco.mju_quat2Mat(R,self.m.geom_quat[g])
            v=self.m.mesh_vert[a:b]@R.reshape(3,3).T+self.m.geom_pos[g]
            radial=v.mean(0)[:2];radial/=np.linalg.norm(radial)
            inner=[eq for eq in ConvexHull(v).equations if np.dot(eq[:2],radial)<-.9]
            if not inner:self.geometry_errors.append('no inner wall face '+n)
            for eq in inner:
                normal=-eq[:3];offset=float(eq[3])
                if not any(np.linalg.norm(normal-nn)<1e-5 and abs(offset-oo)<1e-6 for nn,oo in self.planes):
                    self.planes.append((normal,offset))
            rims.append(float(v[:,2].max()))
        if not self.planes or not rims:self.geometry_errors.append('missing mug cavity');return
        self.z_bottom=float(self.m.geom_pos[self.bottom,2]+self.m.geom_size[self.bottom,1])
        self.z_rim=min(rims)

    def start(self):
        self.started_at=self.last=float(self.d.time)
        self.completed=[False]*3;self.completed_at=[None]*3;self.events=[];self.details={}
        self.success=self.acquired=self.lifted=self.placed=False;self.failure=None
        self.failure_event=None
        self.since={k:None for k in ('approach','lift','pelvis_low','pelvis_tilt','nonfoot_ground','mug_tipped')};self.held_side=None
        self.approach_duration=self.lift_duration=self.max_lift_duration=0.
        self.unavailable=[n for n,i in self.required.items() if i<0]+self.geometry_errors
        if not self.hands:self.unavailable.append('hand contact geometry')
        if self.unavailable:return
        self.baseline=float(self.d.xpos[self.target,2])
        # Fixed worktop frame. Its -Y edge is the employee-facing approach side.
        self.station_origin=self.d.geom_xpos[self.worktop].copy()
        self.station_rotation=self.d.geom_xmat[self.worktop].reshape(3,3).copy()
        objects=np.array([self.d.xpos[self.bowl],self.d.xpos[self.mug]])
        local=(objects-self.station_origin)@self.station_rotation
        self.station_center=objects.mean(0)
        margin=CONFIG['approach']['lateral_margin_m']
        self.x_bounds=[float(local[:,0].min()-margin),float(local[:,0].max()+margin)]
        self.front_y=-float(self.m.geom_size[self.worktop,1])

    def approach(self):
        p=(self.d.xpos[self.pelvis]-self.station_origin)@self.station_rotation
        distance=self.front_y-float(p[1])
        toward=(self.station_center-self.d.xpos[self.torso])[:2]
        forward=self.d.xmat[self.torso].reshape(3,3)[:2,0]
        denom=np.linalg.norm(toward)*np.linalg.norm(forward)
        angle=math.degrees(math.acos(float(np.clip(np.dot(toward,forward)/denom,-1,1)))) if denom>1e-9 else 180.
        cfg=CONFIG['approach']
        ready=cfg['distance_m'][0]<=distance<=cfg['distance_m'][1] and self.x_bounds[0]<=p[0]<=self.x_bounds[1] and angle<=cfg['heading_deg']
        return dict(ready=bool(ready),front_distance_m=distance,lateral_m=float(p[0]),heading_error_deg=angle)

    def vertices(self):
        corners=np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])*self.m.geom_size[self.cube]
        world=corners@self.d.geom_xmat[self.cube].reshape(3,3).T+self.d.geom_xpos[self.cube]
        return (world-self.d.xpos[self.mug])@self.d.xmat[self.mug].reshape(3,3)

    def placement_geometry(self):
        v=self.vertices();tol=CONFIG['placement']['geometry_tolerance_m']
        excess=max(float(np.max(v@n-offset)) for n,offset in self.planes)
        below=self.z_bottom-float(v[:,2].min());above=float(v[:,2].max())-self.z_rim
        inside=bool(max(excess,below,above)<=tol)
        projected=v.copy();projected[:,2]=self.z_rim
        over=bool(all(np.max(projected@n-offset)<=tol for n,offset in self.planes) and below<=tol)
        return dict(inside_cup=inside,over_cup=over,wall_excess_m=excess,bottom_excess_m=below,rim_excess_m=above)

    def contacts(self):
        weight=float(self.m.body_mass[self.target]*np.linalg.norm(self.m.opt.gravity))
        threshold=max(CONFIG['grasp']['min_force_N'],weight*CONFIG['grasp']['min_weight_fraction'])
        result=dict(hand=False,external=False,bottom_support_N=0.,threshold_N=threshold,
                    digits={s:{f:[] for f in ('palm','finger1','finger2','finger3','finger4','finger5')} for s in ('left','right')},
                    hand_normal_N={'left':0.,'right':0.})
        for ci,c in enumerate(self.d.contact):
            geoms=list(map(int,c.geom))
            if min(geoms)<0:continue
            bodies=[int(self.m.geom_bodyid[g]) for g in geoms]
            if self.target not in bodies:continue
            ix=bodies.index(self.target);other=bodies[1-ix];other_g=geoms[1-ix]
            force=np.zeros(6)
            if c.efc_address>=0:mujoco.mj_contactForce(self.m,self.d,ci,force)
            sign=1 if ix==1 else -1
            normal=np.asarray(c.frame[:3])*sign;world=c.frame.reshape(3,3).T@force[:3]*sign
            if other in self.hands:
                if c.dist<=0 or force[0]>CONFIG['grasp']['min_force_N']:result['hand']=True
                side,digit=self.hand_parts[other]
                result['hand_normal_N'][side]+=max(0.,float(force[0]))
                if digit in result['digits'][side] and force[0]>threshold:
                    result['digits'][side][digit].append((normal,world))
            elif force[0]>threshold:result['external']=True
            up=self.d.xmat[self.mug].reshape(3,3)[:,2]
            if other_g==self.bottom and float(np.dot(normal,up))>CONFIG['placement']['support_normal_up_min']:
                result['bottom_support_N']+=max(0.,float(np.dot(world,up)))
        return result

    def grasp(self,c):
        """Sustained real hand contact plus no external support establishes carrying.

        No prescribed digit pair: a 15 mm cube may be pinched, cradled, or held
        against a palm. Mere proximity has no solved normal force and fails.
        The stage timer additionally requires 0.5 s without external support.
        Retain the same carrying hand while its own contact remains valid.
        """
        forces=c['hand_normal_N'];threshold=c['threshold_N']
        valid=[s for s in ('left','right') if forces[s]>threshold]
        if not valid:return None,None
        side=self.held_side if self.held_side in valid else max(valid,key=lambda s:forces[s])
        surfaces=[f for f,rows in c['digits'][side].items() if rows]
        if 'finger1' in surfaces and 'finger2' in surfaces:mode='thumb_index_support'
        elif 'palm' in surfaces and len(surfaces)>1:mode='palm_finger_support'
        elif len(surfaces)>1:mode='multi_finger_support'
        else:mode='single_surface_support'
        return side,mode

    def termination_evidence(self):
        """Solved contacts and world poses only; no speculative COM fall test."""
        cfg=CONFIG['early_termination']
        up=-np.asarray(self.m.opt.gravity,dtype=float)
        up=up/np.linalg.norm(up) if np.linalg.norm(up)>1e-9 else np.array([0.,0.,1.])
        floor_up=self.d.geom_xmat[self.floor].reshape(3,3)[:,2]
        height=float(np.dot(self.d.xpos[self.pelvis]-self.d.geom_xpos[self.floor],floor_up))
        def tilt(body):
            return math.degrees(math.acos(float(np.clip(np.dot(self.d.xmat[body].reshape(3,3)[:,2],up),-1,1))))
        threshold=max(cfg['sugar_drop']['min_upward_force_N'],
                      float(self.m.body_mass[self.target]*np.linalg.norm(self.m.opt.gravity))*cfg['sugar_drop']['min_weight_fraction'])
        support={'ground':0.,'table':0.};surfaces={'ground':set(),'table':set()}
        nonfoot_force=0.;nonfoot=set()
        for ci,c in enumerate(self.d.contact):
            gs=list(map(int,c.geom))
            if min(gs)<0 or c.efc_address<0:continue
            bs=[int(self.m.geom_bodyid[g]) for g in gs]
            sugar_ix=bs.index(self.target) if self.target in bs else None
            robot_ix=next((i for i,b in enumerate(bs) if b in self.robot_bodies and b not in self.foot_bodies),None)
            sugar_surface=None
            if sugar_ix is not None:
                other=gs[1-sugar_ix]
                sugar_surface='ground' if other==self.floor else 'table' if other in self.table_geoms else None
            robot_ground=robot_ix is not None and gs[1-robot_ix]==self.floor
            if sugar_surface is None and not robot_ground:continue
            force=np.zeros(6);mujoco.mj_contactForce(self.m,self.d,ci,force)
            if force[0]<=0:continue
            world=c.frame.reshape(3,3).T@force[:3]
            if sugar_surface is not None:
                sign=1 if sugar_ix==1 else -1
                normal=np.asarray(c.frame[:3])*sign
                upward=float(np.dot(world*sign,up))
                if float(np.dot(normal,up))>=cfg['sugar_drop']['support_normal_up_min'] and upward>0:
                    support[sugar_surface]+=upward;surfaces[sugar_surface].add(self.geom_names[gs[1-sugar_ix]])
            if robot_ground:
                upward=max(0.,float(np.dot(world*(1 if robot_ix==1 else -1),up)))
                nonfoot_force+=upward
                if upward>0:nonfoot.add(self.body_names[bs[robot_ix]])
        return dict(pelvis_height_m=height,pelvis_tilt_deg=tilt(self.pelvis),mug_tilt_deg=tilt(self.mug),
                    nonfoot_ground_force_N=nonfoot_force,nonfoot_ground_bodies=sorted(nonfoot),
                    sugar_ground_support_N=support['ground'],sugar_table_support_N=support['table'],
                    sugar_support_geoms={k:sorted(v) for k,v in surfaces.items()},sugar_force_threshold_N=threshold)

    def check_termination(self,c,side,now,continuous):
        e=self.termination_evidence();cfg=CONFIG['early_termination'];balance=cfg['balance']
        conditions={
            'pelvis_low':e['pelvis_height_m']<=balance['min_pelvis_height_m'],
            'pelvis_tilt':e['pelvis_tilt_deg']>=balance['pelvis_tilt_deg'],
            'nonfoot_ground':e['nonfoot_ground_force_N']>=balance['nonfoot_ground_force_N'],
            'mug_tipped':e['mug_tilt_deg']>=cfg['mug_tipped']['tilt_deg']}
        durations={k:self._duration(k,ready,now,continuous) for k,ready in conditions.items()}
        e.update(conditions=conditions,continuous_duration_s=durations,holding_hand=side,
                 physical_hand_contact=bool(c['hand']))
        fallen=any(conditions[k] and durations[k]+1e-9>=balance['ground_hold_s' if k=='nonfoot_ground' else 'pose_hold_s']
                   for k in ('pelvis_low','pelvis_tilt','nonfoot_ground'))
        candidates={'robot_lost_balance':fallen,
                    'sugar_dropped_ground':side is None and e['sugar_ground_support_N']>e['sugar_force_threshold_N'],
                    'sugar_dropped_table':side is None and e['sugar_table_support_N']>e['sugar_force_threshold_N'],
                    'mug_tipped_over':conditions['mug_tipped'] and durations['mug_tipped']+1e-9>=cfg['mug_tipped']['hold_s']}
        reason=next((k for k in cfg['priority'] if candidates[k]),None)
        if reason:
            self.failure=reason
            self.failure_event=dict(code=reason,sim_time=now,elapsed_s=now-self.started_at,
                                    phase_id=f'COFFEE-0{min(sum(self.completed)+1,3)}',evidence=deepcopy(e))
        return e

    def _duration(self,key,ready,now,continuous):
        if not ready:self.since[key]=None;return 0.
        if not continuous or self.since[key] is None:self.since[key]=now
        return now-self.since[key]

    def _complete(self,i,now,evidence):
        if self.completed[i]:return
        self.completed[i]=True;self.completed_at[i]=now-self.started_at
        self.events.append(dict(stage=i+1,sim_time=now,elapsed_s=now-self.started_at,evidence=deepcopy(evidence)))

    def update(self):
        now=float(self.d.time);dt=now-self.last
        if not math.isfinite(now) or dt<0:raise RuntimeError('Reset Coffee observer after simulation reset')
        if dt==0 or self.success or self.failure:return self.status()
        self.last=now
        if self.unavailable:return self.status()
        continuous=dt<=CONFIG['max_observation_gap_s']+1e-9
        c=self.contacts();side,mode=self.grasp(c)
        early=self.check_termination(c,side,now,continuous)
        self.details['early_termination']=early
        # Failure wins over a stage completion at the same solver step.
        if self.failure:return self.status()
        a=self.approach();self.approach_duration=self._duration('approach',a['ready'],now,continuous)
        if self.approach_duration+1e-9>=CONFIG['approach']['hold_s']:self._complete(0,now,a)
        if side:self.acquired=True
        ready=bool(self.completed[0] and side and not c['external'])
        if side!=self.held_side:self.since['lift']=None
        self.held_side=side;self.lift_duration=self._duration('lift',ready,now,continuous)
        self.max_lift_duration=max(self.max_lift_duration,self.lift_duration)
        geo=self.placement_geometry();released=not c['hand']
        support=c['bottom_support_N']>CONFIG['placement']['min_support_force_N']
        self.placed=bool(geo['inside_cup'] and support and released)
        self.details=dict(approach=a,approach_duration_s=self.approach_duration,hand=side,grasp_valid=bool(side),grasp_mode=mode,
            lift_ready=ready,lift_m=float(self.d.xpos[self.target,2]-self.baseline),lift_duration_s=self.lift_duration,
            max_lift_duration_s=self.max_lift_duration,external_support=c['external'],released=released,
            bottom_support_N=c['bottom_support_N'],placement_ready=self.placed,
            planned_release=bool(released and geo['over_cup']),contact_threshold_N=c['threshold_N'],hand_normal_N=c['hand_normal_N'],early_termination=early,**geo)
        if self.lift_duration+1e-9>=CONFIG['grasp']['hold_s']:self._complete(1,now,self.details)
        self.lifted=self.completed[1]
        if self.completed[1] and self.placed:self._complete(2,now,self.details);self.success=True
        return self.status()

    def status(self):
        phases=[dict(id=f'COFFEE-0{i+1}',name=n,complete=self.completed[i],budget=CONFIG['stage_budgets'][i],completed_at_s=self.completed_at[i]) for i,n in enumerate(STAGE_NAMES)]
        return dict(task='COFFEE',scoring_condition_version=VERSION,config_sha256=CONFIG_SHA256,
            success=self.success,failure=self.failure,failure_event=deepcopy(self.failure_event),phases=phases,events=deepcopy(self.events),
            details=deepcopy(self.details),unavailable=list(self.unavailable),
            completion_score=sum(p['budget'] for p in phases if p['complete']))
