"""Check actual task-reset contacts and propose robot starts on authored operation sides."""
import os;os.environ.setdefault('MUJOCO_GL','egl')
import sys,json,math
from pathlib import Path
import numpy as np,mujoco
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.env import SceneEnv
from humanoidbench.tasks import catalog,spec,apply_reset
from humanoidbench.controllers.groot_wbc import GrootWBC
from humanoidbench.execution.plans import program
from humanoidbench.execution.geometry import Geometry
P={
'office':[(2.25,1.22),(2.25,1.65),(6.82,2.7),(2.65,4.95),(2.75,1.3),(3.2,1.7),(1,4.8),(4.1,1.7),(1,4.8),(6.82,2.7)],
'retail':[(8.65,2.7),(1.85,6.6),(8.8,1.9),(1.5,6.6),(8.55,2.48),(4.1,5.7),(1.65,4.8),(3.9,1),(3.12,.8),(3.9,1)],
'factory':[(1.35,1.05),(1.78,1.05),(2.16,1.05),(1.69,7.3),(5.2,6.05),(10.7,5.1),(2,5.8),(2.35,4.05),(1.35,1.05),(.95,4.45)],
'reference_apartment':[(6.85,4.35),(6.85,3.02),(1.25,3.32),(3.23,8.65),(6.85,3.65),(2.9,7.85),(3,3.4),(7,3.2),(1,10.95),(6.85,4.85)],
 'three_bedroom_v10':[(9,7.42),(9,8.2),(4,7.02),(1.9,7.6),(9,7.85),(2.65,7.4),(7.2,11.1),(9.2,9.67),(6.2,3.9),(9,7.17)]}
rows=[];spawns={}
for scene in P:
 e=SceneEnv(scene,robot=True);m,d=e.model,e.data;c=GrootWBC(e);g=Geometry(e);spawns[scene]={}
 robot=np.array([m.body(m.geom_bodyid[i]).name.startswith('g1_') for i in range(m.ngeom)])
 for row in [t for t in catalog() if scene in t['scenes']]:
  tid=row['id'];e.task=spec(scene,tid);e.reset();c.reset(initialize_pose=True);first=program(scene,tid)['steps'][0];target=g.grasp(first['object'],first.get('handle',False));wanted=np.array(P[scene][int(tid[1:])-1]);direction=wanted-target[:2];direction/=np.linalg.norm(direction);angle=math.atan2(-direction[1],-direction[0]);q=c.rootqa
  taskbody=set()
  for n in e.task['objects']:
   b=m.body(n).id
   taskbody.add(b)
   taskbody.update(i for i in range(m.nbody) if m.body_parentid[i]==b)
  # Probe nearby positions ONLY on the requested operating side.
  candidates=[]
  for delta in [0,.12,-.12,.25,-.25,.4,-.4,.55]:
   for lateral in [0,.12,-.12,.25,-.25]:
    pos=wanted+direction*delta+np.array([-direction[1],direction[0]])*lateral
    d.qpos[q:q+2]=pos;d.qpos[q+3:q+7]=[math.cos(angle/2),0,0,math.sin(angle/2)];mujoco.mj_forward(m,d)
    bad=[]
    for ct in d.contact:
     if robot[ct.geom1]!=robot[ct.geom2] and ct.dist<-.002:
      names=[m.body(m.geom_bodyid[i]).name for i in [ct.geom1,ct.geom2]]
      if any('ankle_roll' in n for n in names) and ct.pos[2]<.08 and abs(ct.frame[2])>.9:continue
      bad.append((names,float(ct.dist)))
    if not bad:candidates.append((delta*delta+lateral*lateral,pos.copy()))
  ok=bool(candidates);pos=min(candidates,key=lambda v:v[0])[1] if ok else wanted
  d.qpos[q:q+2]=pos;d.qpos[q+3:q+7]=[math.cos(angle/2),0,0,math.sin(angle/2)];mujoco.mj_forward(m,d)
  spawns[scene][tid]={'xy':pos.tolist(),'yaw':angle,'operation_side':'authored front-side approach','validated':ok}
  hits=[]
  for ct in d.contact:
   a,b=[m.geom_bodyid[i] for i in [ct.geom1,ct.geom2]]
   if ct.dist<-.002 and (a in taskbody or b in taskbody or robot[ct.geom1]!=robot[ct.geom2]):
    names=[m.body(i).name for i in [a,b]]
    if any('ankle_roll' in n for n in names) and ct.pos[2]<.08 and abs(ct.frame[2])>.9:continue
    hits.append({'bodies':names,'geoms':[m.geom(i).name for i in [ct.geom1,ct.geom2]],'depth_mm':round(-ct.dist*1000,2),'point':ct.pos.tolist()})
  # Keep unique pairs, deepest contact.
  uniq={}
  for h in sorted(hits,key=lambda x:x['depth_mm']):uniq[tuple(h['bodies'])]=h
  result={'scene':scene,'task':tid,'spawn_ok':ok,'spawn':spawns[scene][tid],'penetrations':list(uniq.values())};rows.append(result);print(scene,tid,ok,[(h['bodies'],h['depth_mm']) for h in result['penetrations']],flush=True)
 e.close()
out=R/'artifacts/task40_layout_revision';(out/'audit.json').write_text(json.dumps(rows,indent=2));(out/'spawns.json').write_text(json.dumps(spawns,indent=2))
