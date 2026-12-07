"""Real physics support and task predicate checks, not robot execution."""
import os;os.environ.setdefault('MUJOCO_GL','egl')
import sys,json
from pathlib import Path
import numpy as np,mujoco
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.env import SceneEnv
from humanoidbench.execution.geometry import Geometry
from humanoidbench.execution.evaluator import Evaluator
from humanoidbench.execution.plans import program
from humanoidbench.layout import pose_body
from validate_r10_clearance import runtime_r10, check_clearance, BODY
report={'scope':'Authored task definitions, contact clearance, and passive placement support; not full robot execution.','placements':[]}
p=program('retail','R10');places=[s for s in p['steps'] if s['kind']=='place'];assert [s['object'] for s in places]==['R20','R23'] and all(s['destination']=='R01' for s in places)
for task,obj,dest,mode in [('R05','R10','R05','surface'),('R06','R11','R13','inside')]:
 with SceneEnv('retail',task=task) as e:
  g=Geometry(e);lo,hi=g.region(dest,mode);a,b=g.bounds(obj);body=e.model.body(obj).id;pos=e.data.xpos[body].copy();pos[:2]=(lo[:2]+hi[:2])/2;pos[2]+=lo[2]-a[2];pose_body(e,obj,{'position':pos.tolist(),'quaternion':e.data.xquat[body].tolist()})
  for _ in range(500):e.step()
  ev=Evaluator(e,g);ok,details=ev.check({'kind':'place','object':obj,'destination':dest,'mode':mode},{})
  assert ok,(task,details)
  report['placements'].append({'task':task,'predicate_pass_after_1s':True,'details':details})
with runtime_r10() as e:
 g=Geometry(e);lo,hi=g.bounds(BODY);report['cart_total_height_m']=float(hi[2]-lo[2]);assert .89<hi[2]-lo[2]<.96
 for n in ['R20','R23']:
  assert Evaluator(e,g).position_ok(n,BODY,'inside')[0]
  ids=set(g.ids(n));hits=[c.dist for c in e.data.contact if (c.geom1 in ids or c.geom2 in ids) and c.dist<-.002];assert not hits
 report['r10_box_count']=2
 report['r10_cart_clearance']=check_clearance(e)
out=R/'artifacts/storage_products_revision/retail_tasks_validation.json';out.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
