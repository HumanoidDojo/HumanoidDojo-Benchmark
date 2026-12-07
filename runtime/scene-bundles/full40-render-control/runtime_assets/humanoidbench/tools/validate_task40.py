"""Validate task asset references, resets, robot actuator coverage and new mechanisms."""
from pathlib import Path
import sys,json,hashlib,numpy as np,mujoco
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.env import SceneEnv,SCENES
from humanoidbench.tasks import catalog,spec,apply_reset
rows=[]
for scene in SCENES:
 with SceneEnv(scene,robot=True) as env:
  m,d=env.model,env.data;assert m.nu==43
  for side in ['left','right']:
   hand=[m.actuator(i).name for i in range(m.nu) if f'{side}_hand_' in m.actuator(i).name];assert len(hand)==7,(scene,hand)
  for row in catalog():
   if scene not in row['scenes']:continue
   task=spec(scene,row['id']);missing=[name for name in task['objects'] if mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,name)<0];assert not missing,(scene,row['id'],missing)
   mujoco.mj_resetData(m,d);apply_reset(m,d,task);initial=d.xpos.copy()
   # Compile/reset checks include robot. Passive scene settling is checked separately,
   # since the robot has no standing controller and will fall under zero control.
   assert np.isfinite(d.qpos).all()
   rows.append({'scene':scene,'id':row['id'],'assets':task['objects'],'reset_valid':True,'robot_actuators':43,'dex3_actuators_per_hand':7,'policy_success_tested':False})
 with SceneEnv(scene) as env:
  m,d=env.model,env.data
  for _ in range(150):env.step()
  assert np.isfinite(d.qpos).all() and not any(w.number for w in d.warning),(scene,'unstable')
  moved=[]
  for i in range(m.nbody):
   if m.body(i).name.startswith('H_'):moved.append((m.body(i).name,d.xpos[i].round(3).tolist()))
  print(scene,'passive finite',moved,flush=True)
  if scene in ['reference_apartment']:
   env.reset();p=m.joint('H_trash_pedal_joint').id;l=m.joint('H_trash_lid_joint').id;peak=0
   for _ in range(400):d.qfrc_applied[m.jnt_dofadr[p]]=3.0;env.step();peak=max(peak,float(d.qpos[m.jnt_qposadr[l]]))
   print(scene,'pedal lid degrees',np.degrees(peak),flush=True)
   assert peak>.6,(scene,'pedal linkage blocked',peak)
print('TASK40_VALIDATED',len(rows),'scene/task variants',flush=True)
(R/'artifacts/tasks40/validation.json').write_text(json.dumps({'logical_tasks':40,'scene_variants':len(rows),'results':rows},ensure_ascii=False,indent=2))
