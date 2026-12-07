import os;os.environ['MUJOCO_GL']='egl'
import sys,json
from pathlib import Path
import numpy as np,mujoco
from PIL import Image
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.env import SceneEnv
O=R/'artifacts/o04_lower_cupboard';O.mkdir(exist_ok=True)
with SceneEnv('office',task='O04') as e:
 m,d=e.model,e.data;names=['O04_lower_left','O04_lower_right'];ids=[m.body(n).id for n in names];joints=[m.body_jntadr[b] for b in ids];checks=[]
 for left,right in [(a,0) for a in range(0,106,15)]+[(0,a) for a in range(0,106,15)]+[(a,a) for a in range(0,106,15)]:
  for j,a,sign in zip(joints,[left,right],[-1,1]):d.qpos[m.jnt_qposadr[j]]=np.deg2rad(a)*sign
  mujoco.mj_forward(m,d);hits=[]
  for c in d.contact:
   bs=[int(m.geom_bodyid[g]) for g in [c.geom1,c.geom2]]
   if any(b in ids for b in bs) and c.dist<-.002:hits.append([*[m.body(b).name for b in bs],float(c.dist)])
  assert not hits,(left,right,hits);checks.append([left,right])
 cam=mujoco.MjvCamera();mujoco.mjv_defaultCamera(cam);cam.lookat[:]=[2.8,5.72,.65];cam.distance=2.0;cam.azimuth=90;cam.elevation=-14;e.camera=lambda *args:cam
 # Eye is in front (-Y), toward the cabinet.
 for state,angles in [('closed',[0,0]),('open',[-85,85])]:
  for j,a in zip(joints,angles):d.qpos[m.jnt_qposadr[j]]=np.deg2rad(a)
  mujoco.mj_forward(m,d);Image.fromarray(e.render(width=1000,height=900)).save(O/(state+'.png'))
 (O/'validation.json').write_text(json.dumps({'door_sweep_samples':checks,'penetrations_over_2mm':0,'scope':'kinematic joint sweep, not robot opening execution'},indent=2));print('24 door configurations clear')
