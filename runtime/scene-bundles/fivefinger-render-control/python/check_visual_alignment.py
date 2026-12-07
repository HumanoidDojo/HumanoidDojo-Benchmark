import sys,json,gc
from pathlib import Path
sys.path[:0]=['/opt/control','/bundle/python','/scenes/python']
import mujoco,numpy as np
from pxr import Usd
from load_visual import load
import fivefinger
visual,vdata=load('/scenes');stage=Usd.Stage.Open('/bundle/Right80_Portable/Open_MovingCamera.usdc')
indices=[int(p.GetName().split('_')[-1]) for p in stage.GetPrimAtPath('/World/G1').GetChildren()]
rows=[]
for task in ['S01','S02','S03','S04']:
 m=fivefinger.load_model(task)
 for i in indices:
  assert m.geom(i).name==visual.geom(i).name
  assert m.body(int(m.geom_bodyid[i])).name==visual.body(int(visual.geom_bodyid[i])).name
  for key in ['geom_type','geom_size','geom_pos','geom_quat']:assert np.array_equal(getattr(m,key)[i],getattr(visual,key)[i]),(task,i,key)
 rows.append(dict(task=task,matched_robot_geometries=len(indices)))
 del m;gc.collect()
Path('/output/visual-alignment.json').write_text(json.dumps(dict(status='passed',tasks=rows,visual_nq=visual.nq),indent=2));print('visual alignment passed',rows)
