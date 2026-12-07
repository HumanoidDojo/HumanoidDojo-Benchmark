"""Inspect task definitions, physical properties, free rolling, ink contact and initial collisions."""
import os;os.environ.setdefault('MUJOCO_GL','egl')
import sys,json,math
from pathlib import Path
import mujoco,numpy as np
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.env import SceneEnv,SCENES
from humanoidbench.tasks import catalog,spec
from humanoidbench.execution.geometry import Geometry
O=R/'artifacts/task40_revision_20261029'
rows=[]
for sc in SCENES:
 with SceneEnv(sc) as e:
  m,d=e.model,e.data
  for t in [None]+[t['id'] for t in catalog() if sc in t['scenes']]:
   e.task=spec(sc,t) if t else None;e.reset();mujoco.mj_forward(m,d);hits={}
   for ct in d.contact:
    if ct.dist<-.002:
     a,b=[m.body(m.geom_bodyid[g]).name for g in [ct.geom1,ct.geom2]]
     if a==b:continue
     hits[a+'/'+b]=max(hits.get(a+'/'+b,0),round(float(-ct.dist),4))
   rows.append({'scene':sc,'task':t,'initial_penetrations':hits})
  e.task=None;e.reset()
  for _ in range(500):e.step()
  if sc in ['reference_apartment']:
   print(sc,'toy vertical',[(n,round(float(d.xmat[m.body(n).id].reshape(3,3)[2,2]),3),d.xpos[m.body(n).id].tolist()) for n in ['H_doll_floor','H_doll_large','H_doll_small']],flush=True)
  print(sc,'collisions',[(r['task'],r['initial_penetrations']) for r in rows if r['scene']==sc and r['initial_penetrations']],flush=True)
(O/'initial_contacts.json').write_text(json.dumps(rows,indent=2))
# Controlled mechanical load test: forces applied to the CART, not a claim of G1 execution.
rolling=[]
for sc,n,direction in [('factory','F05',[-1,0,0]),('factory','F06',[-1,0,0]),('office','S02',[1,0,0]),('office','O07',[0,-1,0])]:
 with SceneEnv(sc) as e:
  m,d=e.model,e.data;b=m.body(n).id;qa=m.jnt_qposadr[m.body_jntadr[b]]
  # Isolate mechanism on existing floor in a clear test area; then integrate freely.
  d.qpos[qa:qa+3]=[5.,3.,.001];mujoco.mj_forward(m,d)
  g=Geometry(e);keep=set(g.ids(n))
  for gi in range(m.ngeom):
   lo,hi=g.geom_bounds(gi)
   ground=m.geom_type[gi]==mujoco.mjtGeom.mjGEOM_PLANE or (hi[2]<=.02 and min(hi[:2]-lo[:2])>1)
   if gi not in keep and not ground:m.geom_contype[gi]=0;m.geom_conaffinity[gi]=0
  start=d.xpos[b].copy();a=m.body_dofadr[b];mass=m.body_mass[b];force=mass*1.2
  ws=[j for j in range(m.njnt) if m.joint(j).name.startswith(n+'_wheel_')];initial=d.qpos.copy()
  for i in range(750):d.xfrc_applied[b,:3]=np.array(direction)*force if i<450 else 0;e.step()
  shift=d.xpos[b]-start;rotations=[float(d.qpos[m.jnt_qposadr[j]]-initial[m.jnt_qposadr[j]]) for j in ws if 'swivel' not in m.joint(j).name]
  r={'scene':sc,'object':n,'scope':'isolated mechanical force test, not G1 policy','force_N':force,'displacement_m':shift.tolist(),'wheel_rotation_rad':rotations,'unlimited':all(not m.jnt_limited[j] for j in ws),'finite':bool(np.isfinite(d.qpos).all())};rolling.append(r);print('ROLL',r,flush=True)
(O/'rolling.json').write_text(json.dumps(rolling,indent=2))
