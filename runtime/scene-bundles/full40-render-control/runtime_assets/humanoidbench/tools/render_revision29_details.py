import os;os.environ.setdefault('MUJOCO_GL','egl')
from pathlib import Path
import sys,json,numpy as np,mujoco
from PIL import Image
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.env import SceneEnv
O=R/'artifacts/task40_revision_20261029'
def shot(e,n,target,dist,az=90,el=-15):
 cam=mujoco.MjvCamera();mujoco.mjv_defaultCamera(cam);cam.lookat[:]=target;cam.distance=dist;cam.azimuth=az;cam.elevation=el;e.camera=lambda *a:cam;Image.fromarray(e.render(width=1200,height=900)).save(O/(n+'.png'))
for sc,n,target,dist,az,el in [('office','chair',[4.45,3.95,.60],1.7,45,-15),('office','files',[2.60,5.72,.86],1.25,90,-12),('office','drawers',[2.32,2.30,.55],1.7,75,-20),('reference_apartment','trash',[4.6,2.45,.27],1.25,55,-20),('retail','products',[9.2,2.32,.88],1.55,0,-30),('factory','pallet',[.92,5.38,.42],2.1,90,-25),('factory','wheels',[2.35,4.80,.25],1.9,110,-10),('reference_apartment','washer',[3.0,4.08,.46],1.3,90,-10)]:
 with SceneEnv(sc) as e:shot(e,n,target,dist,az,el)
with SceneEnv('office',task='O10') as e:
 m,d=e.model,e.data;shot(e,'Robot_before',[7.306,2.85,1.04],.85,0,0);b=e.whiteboard.eraser;a=m.jnt_qposadr[m.body_jntadr[b]];old=d.qpos.copy();points=d.xpos[e.whiteboard.marks].copy()
 for point in points:
  d.qpos[a:a+3]=point+[-.05,0,0];d.qpos[a+3:a+7]=[2**-.5,0,-2**-.5,0];mujoco.mj_forward(m,d);e.whiteboard.apply(m,d)
 negative=e.whiteboard.coverage;touch=0
 for point in points:
  d.qpos[a:a+3]=point+[.0015,0,0];mujoco.mj_forward(m,d);touch+=any({int(m.geom_bodyid[c.geom1]),int(m.geom_bodyid[c.geom2])}=={e.whiteboard.eraser,e.whiteboard.board} for c in d.contact);e.whiteboard.apply(m,d)
 result={'scope':'contact-fixture test, not complete G1 grasp/wipe execution','text':'Robot','ink_segments':len(points),'negative_air_gap_erased':negative,'positive_contact_points':touch,'erased_fraction':e.whiteboard.coverage};assert negative==0 and e.whiteboard.coverage==1
 d.qpos[:]=old;mujoco.mj_forward(m,d);shot(e,'Robot_after_contact_fixture',[7.306,2.85,1.04],.85,0,0);(O/'Robot_erasure.json').write_text(json.dumps(result,indent=2));print(result)
for sc in ['reference_apartment']:
 with SceneEnv(sc,task='H08') as e:
  m,d=e.model,e.data;door=e.task['objects'][0];j=m.body_jntadr[m.body(door).id];d.qpos[m.jnt_qposadr[j]]=1.3
  other='fridge_door_1' if sc=='reference_apartment' else 'kitchen_fridge_part0__rc__fridge_right_door'
  jo=m.body_jntadr[m.body(other).id];d.qpos[m.jnt_qposadr[jo]]=m.jnt_range[jo,0] if abs(m.jnt_range[jo,0])>abs(m.jnt_range[jo,1]) else m.jnt_range[jo,1]
  mujoco.mj_forward(m,d);pos=d.xpos[m.body('H_fruit').id];shot(e,sc+'_fruit',pos,1.35,0,-15)
