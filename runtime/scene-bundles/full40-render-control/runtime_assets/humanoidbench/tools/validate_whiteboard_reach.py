"""Separate kinematic G1 reach and contact-fixture erasure checks; NOT a task rollout."""
import os;os.environ.setdefault('MUJOCO_GL','egl')
import sys,json,math
from pathlib import Path
import numpy as np,mujoco
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.env import SceneEnv
from humanoidbench.execution.controller import TaskController
from humanoidbench.execution.plans import program
out=R/'artifacts/task40_detail_revision'
with SceneEnv('office',robot=True,task='O10') as e:
 m,d=e.model,e.data;c=TaskController(e,program('office','O10'),lambda *a:None);c.c.reset(initialize_pose=True);q=c.c.rootqa
 d.qpos[q:q+2]=[6.84,2.90];d.qpos[q+3:q+7]=[1,0,0,0];mujoco.mj_forward(m,d);c.c.target=d.qpos[c.qa].copy()
 center,rot,half=e.whiteboard.wipe_region(d);errors=[];poses=[];collisions=[]
 for b in e.whiteboard.marks:
  target=d.xpos[b]+rot@np.array([0,-.10,0])
  for _ in range(10):c.ik('right',target)
  d.qpos[c.qa]=c.c.target;mujoco.mj_forward(m,d);errors.append(float(np.linalg.norm(d.site_xpos[m.site('g1_right_grasp').id]-target)));poses.append(d.qpos.copy())
  for ct in d.contact:
   names=[m.body(m.geom_bodyid[g]).name for g in [ct.geom1,ct.geom2]]
   if ct.dist<-.002 and sum(n.startswith('g1_') for n in names)==1 and not any('ankle_roll' in n for n in names):collisions.append({'names':names,'depth_m':float(-ct.dist)})
 reach={'scope':'kinematic arm reach only; not a successful grasp or wipe rollout','points':len(errors),'max_position_error_m':max(errors),'all_within_1cm':max(errors)<.01,'robot_environment_penetrations':collisions,'grasp_site_standoff_m':.10,'height_m':[float(center[2]-half[2]),float(center[2]+half[2])]}
 e.reset();b=e.whiteboard.eraser;j=m.body_jntadr[b];a=m.jnt_qposadr[j];baseline=d.qpos.copy();inkpos=d.xpos[e.whiteboard.marks].copy()
 # A free eraser fixture places the felt side against the board. Positive test
 # uses real MuJoCo collision detection; negative test keeps a 5 cm air gap.
 quat=[math.sqrt(.5),0,-math.sqrt(.5),0]
 for point in inkpos:
  d.qpos[a:a+3]=point+[-.05,0,0];d.qpos[a+3:a+7]=quat;mujoco.mj_forward(m,d);e.whiteboard.apply(m,d)
 negative=e.whiteboard.coverage;touches=0
 for point in inkpos:
  d.qpos[a:a+3]=point+[.0015,0,0];d.qpos[a+3:a+7]=quat;mujoco.mj_forward(m,d)
  touches+=any({int(m.geom_bodyid[ct.geom1]),int(m.geom_bodyid[ct.geom2])}=={e.whiteboard.eraser,e.whiteboard.board} for ct in d.contact)
  e.whiteboard.apply(m,d)
 result={'reach':reach,'contact_fixture':{'scope':'fixture poses applied at test initialization points; no claim of robot control execution','negative_air_gap_erased_fraction':negative,'contact_points':touches,'points':len(inkpos),'erased_fraction':e.whiteboard.coverage},'full_O10_task_success':False}
 (out/'whiteboard_validation.json').write_text(json.dumps(result,indent=2));np.savez_compressed(out/'g1_reach_poses.npz',qpos=poses);print(json.dumps(result,indent=2))
 assert reach['all_within_1cm'] and not collisions and negative==0 and e.whiteboard.coverage==1
