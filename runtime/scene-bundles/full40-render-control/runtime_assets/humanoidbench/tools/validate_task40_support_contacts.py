"""Support connectivity for every free prop, including task-specific reset poses."""
import sys,json
from pathlib import Path
import mujoco,numpy as np
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.env import SceneEnv,SCENES
from humanoidbench.tasks import catalog,spec
rows=[]
for sc in SCENES:
 e=SceneEnv(sc);m,d=e.model,e.data
 # Diagnostic contact envelope only; source collision geometry is unchanged.
 m.geom_margin[:]=np.maximum(m.geom_margin,.001)
 def owner(b):
  while b:
   j=m.body_jntadr[b]
   if j>=0 and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_FREE:return b
   b=m.body_parentid[b]
  return 0
 owners=[owner(b) for b in range(m.nbody)];free=sorted(set(owners)-{0})
 for tid in [None]+[t['id'] for t in catalog() if sc in t['scenes']]:
  e.task=spec(sc,tid) if tid else None;e.reset();mujoco.mj_forward(m,d);edges={b:set() for b in [0]+free}
  for c in d.contact:
   if c.dist>.001:continue
   a,b=[owners[m.geom_bodyid[g]] for g in [c.geom1,c.geom2]]
   if a!=b:edges[a].add(b);edges[b].add(a)
  reached={0};stack=[0]
  while stack:
   for b in edges[stack.pop()]-reached:reached.add(b);stack.append(b)
  unsupported=[m.body(b).name for b in free if b not in reached];row={'scene':sc,'task':tid,'free_props':len(free),'unsupported_at_1mm':unsupported};rows.append(row);print(sc,tid,unsupported,flush=True)
 e.close()
(R/'artifacts/task40_detail_revision/support_contacts.json').write_text(json.dumps(rows,indent=2))
