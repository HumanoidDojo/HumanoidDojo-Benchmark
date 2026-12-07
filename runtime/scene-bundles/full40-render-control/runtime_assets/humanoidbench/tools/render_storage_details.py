import os;os.environ.setdefault('MUJOCO_GL','egl')
import sys
from pathlib import Path
import mujoco,numpy as np
from PIL import Image
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.env import SceneEnv
out=R/'artifacts/storage_products_revision'
for scene,task,obj,name,dist,azi,el in [('retail','R04','R20','product_detail',.65,-70,-20),('retail','R04','R07','basket_flat',1.1,-75,-32),('office','O08','O09','cushion',1.25,75,-25),('factory','I07','S20','pallet',2.8,110,-30)]:
 with SceneEnv(scene,task=task) as e:
  
  if name=='product_detail':
   keep=e.model.body(obj).id
   for i in range(e.model.ngeom):
    if e.model.geom_bodyid[i]!=keep:e.model.geom_group[i]=5
  cam=mujoco.MjvCamera();mujoco.mjv_defaultCamera(cam);cam.lookat[:]=e.data.xpos[e.model.body(obj).id]+[0,0,.13];cam.distance=dist;cam.azimuth=azi;cam.elevation=el;e.camera=lambda *a:cam
  Image.fromarray(e.render(width=1000,height=800)).save(out/f'{name}.png')
