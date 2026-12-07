import os;os.environ.setdefault('MUJOCO_GL','egl')
from pathlib import Path
import sys,mujoco,numpy as np
from PIL import Image
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R));O=R/'artifacts/task40_followup_20261029'
from humanoidbench.env import SceneEnv
with SceneEnv('office') as e:
 cam=mujoco.MjvCamera();mujoco.mjv_defaultCamera(cam);cam.lookat[:]=[4.45,3.95,.58];cam.distance=1.8;cam.azimuth=225;cam.elevation=-20;e.camera=lambda *a:cam;Image.fromarray(e.render(width=1200,height=900)).save(O/'chair_front.png')
