"""Contact-only G1/Dex3 carton lift test, with an explicit pelvis weld test fixture."""
from pathlib import Path
import sys,json,argparse
import numpy as np,mujoco
from scipy.spatial.transform import Rotation
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.env import SceneEnv
p=argparse.ArgumentParser();p.add_argument('--squeeze',type=float,default=.06);p.add_argument('--height',type=float,default=.32);p.add_argument('--duration',type=float,default=8);p.add_argument('--free-base',action='store_true');args=p.parse_args()
out=R/'artifacts'/('g1_box_lift_wbc' if args.free_base else 'g1_box_lift');out.mkdir(exist_ok=True)
e=SceneEnv('factory',robot=True,task='I10')
wbc=None
if not args.free_base:
 import xml.etree.ElementTree as ET
 xml=ET.parse(e.xml_path).getroot()
 for node in xml.iter():
  if 'file' in node.attrib:node.set('file',str((e.xml_path.parent/node.get('file')).resolve()))
 xml.find(".//body[@name='g1_pelvis']").set('pos','2 1.4 .793')
 eq=xml.find('equality')
 if eq is None:eq=ET.SubElement(xml,'equality')
 ET.SubElement(eq,'weld',name='test_pelvis_fixture',body1='g1_pelvis',solref='.004 1')
 m=mujoco.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'));d=mujoco.MjData(m);e.model=m;e.data=d;e.reset()
 (R/'artifacts/g1_box_lift/test_fixture.xml').write_text(ET.tostring(xml,encoding='unicode'))
else:m,d=e.model,e.data
box=m.body('F11').id;pelvis=m.body('g1_pelvis').id;bj=m.body_jntadr[box];ba=m.jnt_qposadr[bj];root=m.body_jntadr[pelvis];ra=m.jnt_qposadr[root];rv=m.jnt_dofadr[root]
# Initial arrangement only: box stays a free dynamic body throughout rollout.
d.qpos[ba:ba+3]=[2,1.75,.81];d.qpos[ra:ra+3]=[2,1.4,.793];mujoco.mj_forward(m,d)
if args.free_base:
 from humanoidbench.controllers.groot_wbc import GrootWBC
 wbc=GrootWBC(e);wbc.reset(initialize_pose=True)
basepos=d.xpos[pelvis].copy();basequat=d.xquat[pelvis].copy()
jids=m.actuator_trnid[:,0];qa=m.jnt_qposadr[jids];va=m.jnt_dofadr[jids];neutral=d.qpos[qa].copy()
arm_indices={side:np.array([a for a,j in enumerate(jids) if f'g1_{side}_' in m.joint(j).name and any(x in m.joint(j).name for x in ['shoulder','elbow','wrist'])]) for side in ['left','right']}
plan=mujoco.MjData(m);plan.qpos[:]=d.qpos;mujoco.mj_forward(m,plan)
initialR={s:plan.site_xmat[m.site('g1_'+s+'_grasp').id].reshape(3,3).copy() for s in arm_indices}
for side in initialR:initialR[side]=initialR[side]@Rotation.from_euler('x',90 if side=='left' else -90,degrees=True).as_matrix()
def ik(side,pos,seed):
 ids=arm_indices[side];qadr=qa[ids];vadr=va[ids];si=m.site('g1_'+side+'_grasp').id;plan.qpos[qa]=seed
 if wbc:plan.qpos[ra:ra+7]=d.qpos[ra:ra+7];plan.qpos[qa[:15]]=d.qpos[qa[:15]]
 for _ in range(60):
  mujoco.mj_kinematics(m,plan);mujoco.mj_comPos(m,plan);err=pos-plan.site_xpos[si];rot=Rotation.from_matrix(initialR[side]@plan.site_xmat[si].reshape(3,3).T).as_rotvec();jp=np.zeros((3,m.nv));jr=np.zeros((3,m.nv));mujoco.mj_jacSite(m,plan,jp,jr,si)
  J=np.vstack([jp[:,vadr],jr[:,vadr]*.2]);delta=np.r_[err,rot*.2];dq=J.T@np.linalg.solve(J@J.T+np.eye(6)*.0001,delta);plan.qpos[qadr]+=np.clip(dq,-.15,.15);plan.qpos[qadr]=np.clip(plan.qpos[qadr],m.jnt_range[jids[ids],0]+.001,m.jnt_range[jids[ids],1]-.001)
  if np.linalg.norm(delta)<1e-5:break
 return plan.qpos[qa].copy()
# Palm planes face inward; approach from outside the box without initial penetration.
def target(width,z,seed):
 for s,sign in [('left',-1),('right',1)]:seed=ik(s,np.array([2+sign*width,1.76,z]),seed)
 return seed
pre=target(.30,.91,neutral.copy());d.qpos[qa]=pre;mujoco.mj_forward(m,d)
qtar=pre.copy();kp=np.array([8 if '_hand_' in m.joint(j).name else 20 if 'wrist' in m.joint(j).name else 80 if any(x in m.joint(j).name for x in ['shoulder','elbow']) else 150 for j in jids]);kd=np.array([.08 if '_hand_' in m.joint(j).name else .5 if 'wrist' in m.joint(j).name else 2 if any(x in m.joint(j).name for x in ['shoulder','elbow']) else 5 for j in jids])
m.opt.integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST
servo_ids=np.arange(15,m.nu) if wbc else np.arange(m.nu)
m.actuator_gainprm[servo_ids,0]=kp[servo_ids];m.actuator_biastype[servo_ids]=mujoco.mjtBias.mjBIAS_AFFINE;m.actuator_biasprm[servo_ids,1]=-kp[servo_ids];m.actuator_biasprm[servo_ids,2]=-kd[servo_ids]
if wbc:wbc.reset()
limits=m.jnt_actfrcrange[jids].copy();rows=[];frames=[];vels=[];times=[];initial_bottom=.81;maxhold=hold=0.;peak=0.;initialpenetration=min([c.dist for c in d.contact if box in [m.geom_bodyid[c.geom1],m.geom_bodyid[c.geom2]]]+[0])
for step in range(round(args.duration/m.opt.timestep)):
 t=step*m.opt.timestep
 # 0-1 settle, 1-2.5 squeeze, 2.5-5 lift, 5-8 hold.
 a=np.clip((t-1)/1.5,0,1);a=a*a*(3-2*a);u=np.clip((t-2.5)/2.5,0,1);u=u*u*(3-2*u)
 if step%10==0:qtar=target(.30-(.08+args.squeeze)*a,.91+args.height*u,qtar)
 if wbc:
  wbc.target[15:]=qtar[15:]+d.qfrc_bias[va[15:]]/kp[15:];wbc.update()
 else:d.ctrl[:]=qtar+d.qfrc_bias[va]/kp
 # Pelvis fixture is in the test model. No applied forces or runtime pose writes on carton.
 d.qfrc_applied[:]=0
 e.step();mujoco.mj_forward(m,d)
 contact_sides=set();support=False;forces={}
 for i,c in enumerate(d.contact):
  bodies=[int(m.geom_bodyid[c.geom1]),int(m.geom_bodyid[c.geom2])]
  if box not in bodies:continue
  other=m.body(bodies[1] if bodies[0]==box else bodies[0]).name
  if other.startswith('g1_') and any(part in other for part in ['_hand_','_wrist_','_elbow_','_shoulder_']):
   side='left' if 'left' in other else 'right' if 'right' in other else 'torso';contact_sides.add(side)
  elif not other.startswith('g1_'):support=True
  f=np.zeros(6);mujoco.mj_contactForce(m,d,i,f);forces[other]=forces.get(other,0)+float(np.linalg.norm(f[:3]))
 geom=m.geom('factory_c935').id;bottom=float(d.geom_xpos[geom,2]-np.abs(d.geom_xmat[geom].reshape(3,3)[2])@m.geom_size[geom]);lift=bottom-initial_bottom;peak=max(peak,lift)
 good=lift>.10 and not support and {'left','right'}.issubset(contact_sides);hold=hold+m.opt.timestep if good else 0;maxhold=max(hold,maxhold)
 if step%20==0:
  frames.append(d.qpos.copy());vels.append(d.qvel.copy());times.append(d.time);rows.append({'t':d.time,'lift_m':lift,'bottom_m':bottom,'box_position':d.xpos[box].tolist(),'contacts':sorted(contact_sides),'support':support,'forces_N':forces,'grasp_positions':{s:d.site_xpos[m.site('g1_'+s+'_grasp').id].tolist() for s in ['left','right']}})
 if step%250==0:print(round(t,2),round(lift,3),contact_sides,flush=True)
out.mkdir(exist_ok=True)
report={'success':bool(maxhold>=1 and d.xpos[pelvis,2]>.45 and d.xmat[pelvis].reshape(3,3)[2,2]>.5),'configuration':vars(args),'task_complete':False,'scope_lift_only':True,'scope':'I10 lift subtask; '+('GR00T WBC free base' if wbc else 'pelvis weld fixture')+'; no cart placement','controller':'implicit joint PD servo; original joint torque limits','box':'F11','mass_kg':float(m.body_mass[box]),'box_size_m':[.32,.24,.20],'initial_bottom_m':initial_bottom,'max_lift_m':peak,'continuous_two_hand_hold_s':maxhold,'balance_assist':False if wbc else 'pelvis weld fixture','whole_body_controller':'GR00T WBC' if wbc else None,'robot_final_height_m':float(d.xpos[pelvis,2]),'box_pose_writes_after_start':0,'box_applied_forces':False,'box_welds':False,'initial_box_penetration_m':initialpenetration,'evaluator_version':'2: robot elbow contact is arm support, not environment support','criteria':'box bottom >= 10cm above initial support, bilateral robot arm/hand contact, no environment support, held >=1s','rows':rows}
(out/'result.json').write_text(json.dumps(report,indent=2));np.savez_compressed(out/'trajectory.npz',qpos=frames,qvel=vels,time=times,scene='factory',task='I10',robot=True);print({k:v for k,v in report.items() if k!='rows'},flush=True)
