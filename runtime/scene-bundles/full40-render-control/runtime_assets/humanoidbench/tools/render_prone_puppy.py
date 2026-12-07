import os;os.environ.setdefault('MUJOCO_GL','egl')
import sys,json
from pathlib import Path
import numpy as np,mujoco
from PIL import Image
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.env import SceneEnv
from humanoidbench.execution.geometry import Geometry
O=R/'artifacts/prone_puppy';O.mkdir(exist_ok=True)
with SceneEnv('reference_apartment',task='H06') as e:
 lo,hi=Geometry(e).bounds('H_doll_floor')
 for label,az in [('front',0),('three_quarter',35),('side',90)]:
  cam=mujoco.MjvCamera();mujoco.mjv_defaultCamera(cam);cam.lookat[:]=(lo+hi)/2;cam.distance=.86;cam.azimuth=az;cam.elevation=-25;e.camera=lambda *a:cam
  Image.fromarray(e.render(width=1000,height=800)).save(O/f'mujoco_{label}.png')
 print('bounds',lo,hi)
