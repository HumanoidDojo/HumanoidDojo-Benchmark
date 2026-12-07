"""Geometry sweeps and passive support checks, NOT a robot task success test."""
import os;os.environ.setdefault('MUJOCO_GL','egl')
import sys,json
from pathlib import Path
import numpy as np,mujoco
from PIL import Image,ImageDraw
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.env import SceneEnv
from humanoidbench.execution.geometry import Geometry
from humanoidbench.execution.plans import program
from humanoidbench.layout import pose_body,descendants
from humanoidbench.controllers.groot_wbc import GrootWBC
O=R/'artifacts/storage_products_revision';O.mkdir(exist_ok=True);report={'scope':'Initial layouts, passive settling, kinematic cart/standing-robot path sweep and empty placement slots. Not a completed manipulation test.','routes':[],'placements':[]}
for task,cart in [('I08','F06'),('I09','F05')]:
 e=SceneEnv('factory',task=task,robot=True);m,d=e.model,e.data;c=GrootWBC(e);c.reset(initialize_pose=True);g=Geometry(e)
 step=next(s for s in program('factory',task)['steps'] if s['kind']=='push');goal=np.array(step['goal_xy']);b=m.body(cart).id;start=d.xpos[b].copy();quat=d.xquat[b].copy();cartids=descendants(m,b);pelvis=m.body('g1_pelvis').id;qa=m.jnt_qposadr[m.body_jntadr[pelvis]]
 # Both carts are pushed along their authored local -X axis.
 forward=-d.xmat[b].reshape(3,3)[:2,0];direction=goal-start[:2];assert direction@forward>0
 yaw=float(np.arctan2(forward[1],forward[0]));bad=[]
 for t in np.linspace(0,1,25):
  pos=start.copy();pos[:2]=start[:2]*(1-t)+goal*t;pose_body(e,cart,{'position':pos.tolist(),'quaternion':quat.tolist()})
  d.qpos[qa:qa+2]=pos[:2]-forward*(1.15 if cart=='F06' else 1.02);d.qpos[qa+3:qa+7]=[np.cos(yaw/2),0,0,np.sin(yaw/2)];mujoco.mj_forward(m,d)
  for ct in d.contact:
   if ct.dist>=-.002:continue
   bs=[int(m.geom_bodyid[x]) for x in [ct.geom1,ct.geom2]];names=[m.body(x).name for x in bs]
   if all(n.startswith('g1_') for n in names) or all(x in cartids for x in bs):continue
   if ct.pos[2]<.08 and abs(ct.frame[2])>.9:continue
   if cartids.intersection(bs) or any(n.startswith('g1_') for n in names):bad.append([round(float(t),2),names,float(ct.dist)])
 assert not bad,(task,bad[:8]);report['routes'].append({'task':task,'cart':cart,'start':start.tolist(),'goal':goal.tolist(),'destination':step['destination'],'sweep_samples':25,'penetrations_over_2mm':bad})
 e.close()
for task,obj,dest in [('I05','F10','F04'),('I07','F08','F02')]:
 with SceneEnv('factory',task=task) as e:
  m,d=e.model,e.data;g=Geometry(e);lo,hi=g.region(dest);a,b=g.bounds(obj);body=m.body(obj).id;pos=d.xpos[body].copy();pos[:2]=(lo[:2]+hi[:2])/2;pos[2]+=lo[2]-a[2];pose_body(e,obj,{'position':pos.tolist(),'quaternion':d.xquat[body].tolist()})
  for _ in range(500):e.step()
  contacts=[];bad=[];ids=descendants(m,body)
  for ct in d.contact:
   bs=[int(m.geom_bodyid[x]) for x in [ct.geom1,ct.geom2]]
   if not ids.intersection(bs):continue
   names=[m.body(x).name for x in bs]
   if dest in names:contacts.append(names)
   if ct.dist<-.002:bad.append(names)
  assert contacts and not bad,(task,bad,contacts)
  report['placements'].append({'task':task,'destination':dest,'empty_region':[lo.tolist(),hi.tolist()],'supported_after_1s':True})

(O/'routes_validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
