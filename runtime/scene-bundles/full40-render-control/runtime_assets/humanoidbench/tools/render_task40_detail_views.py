"""Render source-derived detail views and explicitly labelled test-fixture evidence."""
import os;os.environ.setdefault('MUJOCO_GL','egl')
from pathlib import Path
import sys,numpy as np,mujoco,math
from PIL import Image
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.env import SceneEnv
O=R/'artifacts/task40_detail_revision'
def render(e,name,target,distance,az=90,el=-15):
 cam=mujoco.MjvCamera();mujoco.mjv_defaultCamera(cam);cam.lookat[:]=target;cam.distance=distance;cam.azimuth=az;cam.elevation=el;e.camera=lambda *a:cam;Image.fromarray(e.render(width=1000,height=800)).save(O/name)
with SceneEnv('office',task='O04') as e:render(e,'O04_open_shelf.png',[2.8,5.72,.67],1.9)
with SceneEnv('factory',task='I06') as e:render(e,'I06_frame.png',[10.75,5.7,1.1],3.1)
with SceneEnv('office',robot=True,task='O10') as e:
 e.data.qpos[:]=np.load(O/'g1_reach_poses.npz')['qpos'][12];mujoco.mj_forward(e.model,e.data);render(e,'O10_g1_reach.png',[7.08,2.94,.95],1.9,45,-20)
with SceneEnv('office',task='O10') as e:
 m,d=e.model,e.data;render(e,'O10_ink_before.png',[7.306,2.925,1.04],.9,0,-5)
 b=e.whiteboard.eraser;a=m.jnt_qposadr[m.body_jntadr[b]];old=d.qpos.copy()
 for point in d.xpos[e.whiteboard.marks].copy():
  d.qpos[a:a+3]=point+[.0015,0,0];d.qpos[a+3:a+7]=[2**-.5,0,-2**-.5,0];mujoco.mj_forward(m,d);e.whiteboard.apply(m,d)
 d.qpos[:]=old;mujoco.mj_forward(m,d);render(e,'O10_ink_after_fixture.png',[7.306,2.925,1.04],.9,0,-5)
