"""Task definitions and author-prescribed initial conditions (no robot policy)."""
from pathlib import Path
import json,numpy as np,mujoco
R=Path(__file__).resolve().parents[1]
def catalog():return json.loads((R/'tasks/catalog40.json').read_text())['tasks']
def spec(scene,task):
 row=next((x.copy() for x in catalog() if x['id']==task),None)
 if row is None or scene not in row['scenes']:raise ValueError(f'{task} is not defined for {scene}')
 row.update(row.get('scene_overrides',{}).get(scene,{}))
 authored=json.loads((R/'scenes'/scene/'task40_authoring.json').read_text());row['objects']=[authored['bindings'][o[1:]] if o.startswith('$') else o for o in row['objects']];row['reset']=authored['resets'].get(task,{});row['joint_reset']=authored.get('joint_resets',{}).get(task,{});row['source_sha256']=authored['source_sha256'];row['robot_spawn']=authored.get('robot_spawns',{}).get(task);row['goals']=authored.get('goals',{}).get(task,{});row['layout']=authored.get('layout_overrides',{}).get(task,{});return row
def apply_reset(m,d,row):
 for name,pose in row['reset'].items():
  b=m.body(name).id;j=m.body_jntadr[b]
  if j<0 or m.jnt_type[j]!=mujoco.mjtJoint.mjJNT_FREE:raise ValueError(f'{name} is not a free task prop')
  a=m.jnt_qposadr[j];d.qpos[a:a+3]=pose['position'];d.qpos[a+3:a+7]=pose['quaternion']
 for name,value in row.get('joint_reset',{}).items():d.qpos[m.jnt_qposadr[m.joint(name).id]]=value
 spawn=row.get('robot_spawn')
 if spawn and mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'g1_pelvis')>=0:
  b=m.body('g1_pelvis').id;a=m.jnt_qposadr[m.body_jntadr[b]];yaw=spawn['yaw']
  d.qpos[a:a+2]=spawn['xy'];d.qpos[a+3:a+7]=[np.cos(yaw/2),0,0,np.sin(yaw/2)]
 mujoco.mj_forward(m,d)
