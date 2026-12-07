import json,mujoco,numpy as np
from pathlib import Path
from humanoidbench.env import SceneEnv
from humanoidbench.execution.geometry import Geometry
out={}
for task,body in [('H04','H_doll_bed'),('H06','H_doll_floor'),('H09','H_doll_floor')]:
 with SceneEnv('reference_apartment',task=task) as e:
  m,d=e.model,e.data;b=m.body(body).id;g=Geometry(e);p=d.xpos[b].copy();q=d.xquat[b].copy();lo,hi=g.bounds(body)
  if task=='H06':
   a,z=g.bounds('H06_fabric_ottoman');assert np.all(lo[:2]>a[:2]) and np.all(hi[:2]<z[:2]);out['dog_seat_edge_clearance_m']=float(min(*(lo[:2]-a[:2]),*(z[:2]-hi[:2])))
  for _ in range(round(2/m.opt.timestep)):mujoco.mj_step(m,d)
  mujoco.mj_forward(m,d);up=float(d.xmat[b].reshape(3,3)[2,2]);drift=float(np.linalg.norm(d.xpos[b]-p))
  out[task]={'initial_quaternion':q.tolist(),'up_axis_after_2s':up,'position_drift_m':drift}
  assert drift<.03,(task,drift)
  if task=='H04':assert up>.95,(task,up)
O=Path('artifacts/plush_position_revision');O.mkdir(exist_ok=True);(O/'validation.json').write_text(json.dumps(out,indent=2));print(out)
