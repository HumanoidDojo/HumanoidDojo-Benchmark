import os;os.environ.setdefault('MUJOCO_GL','egl')
import sys,json,math
from pathlib import Path
import mujoco,numpy as np
from PIL import Image
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R));O=R/'artifacts/fruit_scan_revision_20261029'
from humanoidbench.env import SceneEnv
rows=[]
for sc in ['reference_apartment']:
 with SceneEnv(sc,task='H08') as e:
  m,d=e.model,e.data
  for name in [e.task['objects'][0], 'fridge_door_1' if sc=='reference_apartment' else 'kitchen_fridge_part0__rc__fridge_right_door']:
   j=m.body_jntadr[m.body(name).id];d.qpos[m.jnt_qposadr[j]]=m.jnt_range[j,np.argmax(abs(m.jnt_range[j]))]*.85
  mujoco.mj_forward(m,d);target=[7.99,3.2,.66] if sc=='reference_apartment' else [10,9.68,1.23]
  cam=mujoco.MjvCamera();mujoco.mjv_defaultCamera(cam);cam.lookat[:]=target;cam.distance=1.15;cam.azimuth=0;cam.elevation=-18;e.camera=lambda *a:cam;Image.fromarray(e.render(width=1200,height=900)).save(O/(sc+'_mujoco.png'))
  np.savez_compressed(O/(sc+'.npz'),qpos=d.qpos)
  rows.append({'scene':sc,'target':target,'eye':(np.array(target)+[-1.15*math.cos(math.radians(18)),0,1.15*math.sin(math.radians(18))]).tolist(),'scope':'doors opened for asset inspection, not G1 task execution'})
(O/'cameras.json').write_text(json.dumps(rows,indent=2))
