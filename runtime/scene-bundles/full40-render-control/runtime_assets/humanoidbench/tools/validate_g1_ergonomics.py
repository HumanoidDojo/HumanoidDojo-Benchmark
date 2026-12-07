"""Real model dimensions and static arm reach; does not certify task execution."""
import os;os.environ.setdefault('MUJOCO_GL','egl')
import sys,json,math
from pathlib import Path
import numpy as np,mujoco
from PIL import Image
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.env import SceneEnv
from humanoidbench.execution.controller import TaskController
from humanoidbench.execution.plans import program
from humanoidbench.execution.geometry import Geometry
out=R/'artifacts/g1_ergonomics';rows=[]
for scene,task,obj,xy,yaw in [('factory','I08','F06',[3.50,4.8],math.pi),('factory','I09','F05',[4.58,2.05],math.pi)]:
 with SceneEnv(scene,robot=True,task=task) as e:
  m,d=e.model,e.data;c=TaskController(e,program(scene,task),lambda *a:None);c.c.reset(initialize_pose=True);q=c.c.rootqa
  d.qpos[q:q+2]=xy;d.qpos[q+3:q+7]=[math.cos(yaw/2),0,0,math.sin(yaw/2)];mujoco.mj_forward(m,d);c.c.target=d.qpos[c.qa].copy();g=Geometry(e);center=g.grasp(obj,True);err={}
  for side,offset in [('left',-.15),('right',.15)]:
   target=center+np.array([.10,offset,0])
   for _ in range(12):c.ik(side,target)
   d.qpos[c.qa]=c.c.target;mujoco.mj_forward(m,d);err[side]=float(np.linalg.norm(d.site_xpos[m.site('g1_'+side+'_grasp').id]-target))
  hits=[]
  for ct in d.contact:
   names=[m.body(m.geom_bodyid[x]).name for x in [ct.geom1,ct.geom2]]
   if ct.dist<-.002 and sum(n.startswith('g1_') for n in names)==1 and not any('ankle_roll' in n for n in names):hits.append({'bodies':names,'depth_m':float(-ct.dist)})
  cam=mujoco.MjvCamera();mujoco.mjv_defaultCamera(cam);cam.lookat[:]=[center[0]+.1,center[1],.65];cam.distance=2.6;cam.azimuth=140;cam.elevation=-18;e.camera=lambda *a:cam
  Image.fromarray(e.render(width=1200,height=900)).save(out/f'{obj}_g1.png')
  row={'object':obj,'handle_center_m':center.tolist(),'robot_xy':xy,'arm_position_error_m':err,'robot_environment_penetrations_over_2mm':hits,'scope':'static kinematic reach, not grasp/push rollout'};rows.append(row)
measure=[]
for scene,names in [('factory',['F01','F05','F06','F07_hinge']),('retail',['R01','R02','R08','R13','R06_hinge']),('office',['O01','O02'])]:
 with SceneEnv(scene) as e:
  g=Geometry(e)
  for n in names:
   lo,hi=g.region(n,'upper' if n=='F05' else 'surface');measure.append({'scene':scene,'object':n,'surface_height_m':float(lo[2]),'grasp_m':g.grasp(n,True).tolist()})
(out/'validation.json').write_text(json.dumps({'reach':rows,'measurements':measure},indent=2));print(json.dumps(rows,indent=2))
