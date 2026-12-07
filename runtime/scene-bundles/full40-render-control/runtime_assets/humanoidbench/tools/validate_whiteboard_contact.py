from pathlib import Path
import sys,json,numpy as np,mujoco
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R));from humanoidbench.env import SceneEnv
with SceneEnv('office') as e:
 m,d=e.model,e.data;board=m.body('O05').id;eraser=m.body('O14').id;mark=m.body('WB_MARK_1_2').id
 rot=d.xmat[board].reshape(3,3);normal=rot@np.array([0,-1,0]);pose=rot@np.array([[1,0,0],[0,0,-1],[0,1,0]]);q=np.zeros(4);mujoco.mju_mat2Quat(q,pose.ravel());j=m.body_jntadr[eraser];a=m.jnt_qposadr[j];d.qpos[a:a+3]=d.xpos[mark]+normal*.003;d.qpos[a+3:a+7]=q;mujoco.mj_forward(m,d);p0=d.xpos[eraser].copy();peak=0
 for _ in range(300):
  e.step();peak=max(peak,len([c for c in d.contact if eraser in [m.geom_bodyid[c.geom1],m.geom_bodyid[c.geom2]]]))
 result={'eraser_board_contacts':peak,'erased_marks':int(e.whiteboard.erased.sum()),'total_marks':len(e.whiteboard.marks),'held_displacement_m':float(np.linalg.norm(d.xpos[eraser]-p0)),'method':'physical contact and short-range magnetic force; initial pose only'}
 print(result);assert result['erased_marks']>0;assert result['held_displacement_m']<.15
 (R/'artifacts/tasks40/whiteboard_validation.json').write_text(json.dumps(result,indent=2))
