"""Isolated physical board interaction. Eraser starts magnetically on board, NOT full O10."""
import os;os.environ.setdefault('MUJOCO_GL','egl')
import sys,json
from pathlib import Path
import numpy as np,mujoco
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.env import SceneEnv
from humanoidbench.execution.controller import TaskController
from humanoidbench.execution.plans import program
out=R/'artifacts/task40_detail_revision';data=[]
with SceneEnv('office',robot=True,task='O10') as e:
 m,d=e.model,e.data;c=TaskController(e,program('office','O10'),lambda *a:None);c.c.reset(initialize_pose=True);q=c.c.rootqa
 d.qpos[q:q+2]=[6.84,2.90];d.qpos[q+3:q+7]=[1,0,0,0];b=e.whiteboard.eraser;a=m.jnt_qposadr[m.body_jntadr[b]];d.qpos[a:a+3]=[7.3075,2.64,1.04];d.qpos[a+3:a+7]=[2**-.5,0,-2**-.5,0];mujoco.mj_forward(m,d);c.c.target=d.qpos[c.qa].copy()
 for _ in range(10):c.ik('right',np.array([7.273,2.555,1.00]),np.eye(3),orientation_weight=.3);c.fingers('right',True)
 d.qpos[c.qa]=c.c.target;d.qvel[:]=0;mujoco.mj_forward(m,d);c.c.reset()
 counts=0;qs=[];ink=[]
 for i in range(3000):
  t=d.time
  if i%20==0:c.ik('right',np.array([7.273,2.555+.58*min(1,max(0,(t-.5)/4)),1.00]),np.eye(3),orientation_weight=.3);c.fingers('right',True)
  c.c.update()
  for ids in c.arm.values():d.ctrl[ids]+=d.qfrc_bias[c.va[ids]]/c.c.kp[ids]
  e.step()
  touching=any(b in [m.geom_bodyid[ct.geom1],m.geom_bodyid[ct.geom2]] and any(m.body(m.geom_bodyid[g]).name.startswith('g1_') for g in [ct.geom1,ct.geom2]) for ct in d.contact);counts+=touching
  if i%50==0:qs.append(d.qpos.copy());ink.append(e.whiteboard.erased.copy());data.append({'t':float(d.time),'coverage':e.whiteboard.coverage,'eraser':d.xpos[b].tolist(),'robot_contact':touching})
 result={'scope':'isolated physical pushing of a prepositioned magnetic board eraser; not full O10','after_reset_object_pose_writes':0,'added_welds':0,'added_object_forces':0,'existing_magnetic_board':True,'contact_steps':counts,'erased_fraction':e.whiteboard.coverage,'final_eraser_position':d.xpos[b].tolist()};(out/'g1_board_contact.json').write_text(json.dumps(result,indent=2));np.savez_compressed(out/'g1_board_contact.npz',qpos=qs,ink=ink);print(result)
