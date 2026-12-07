"""Check cross-object fixed collision shapes using exact MuJoCo distances.
Same authored body assemblies are excluded, as their parts intentionally join.
"""
import sys,json
from pathlib import Path
import numpy as np
import mujoco
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.env import SceneEnv
out=R/'artifacts/operation_region_audit';out.mkdir(exist_ok=True)
report=[]
for scene in ['reference_apartment','office','retail','factory']:
 with SceneEnv(scene) as e:
  m,d=e.model,e.data
  movable=np.zeros(m.nbody,dtype=bool);owner=np.zeros(m.nbody,dtype=int)
  for b in range(1,m.nbody):
   p=int(m.body_parentid[b]);movable[b]=movable[p] or bool(m.body_jntnum[b]);owner[b]=owner[p] if p else b
  ids=np.array([g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g]) and not movable[m.geom_bodyid[g]]],dtype=int)
  center=np.array([d.geom_xpos[g]+d.geom_xmat[g].reshape(3,3)@m.geom_aabb[g,:3] for g in ids])
  ext=np.array([np.abs(d.geom_xmat[g].reshape(3,3))@m.geom_aabb[g,3:] for g in ids]);lo,hi=center-ext,center+ext
  hits={};checked=0
  for i,g in enumerate(ids):
   candidates=np.where(np.all(np.minimum(hi[i],hi)-np.maximum(lo[i],lo)>.002,axis=1))[0]
   for j in candidates:
    if j<=i:continue
    h=int(ids[j]);a=int(m.geom_bodyid[g]);b=int(m.geom_bodyid[h])
    if owner[a]==owner[b]:continue
    distance=mujoco.mj_geomDistance(m,d,int(g),h,0.,None);checked+=1
    if distance < -.002:
     names=tuple(sorted([m.body(a).name,m.body(b).name]));key=' / '.join(names)
     if key not in hits or hits[key]['depth_mm'] < -distance*1000:
      hits[key]={'depth_mm':float(-distance*1000),'geoms':[int(g),h]}
  structural = {}
  if scene=='factory':
   for key in ['Architecture / Warehouse_partitions', 'F07 / Warehouse_partitions']:
    if key in hits:structural[key]=hits.pop(key)
  row={'intentional_wall_frame_junctions':structural,'scene':scene,'exact_pairs_checked':checked,'cross_object_penetrations_over_2mm':hits,
       'scope':'Fixed collision shapes across separate authored object assemblies; same-assembly joints/intersections excluded'}
  report.append(row);print(json.dumps(row),flush=True)
(out/'fixed_intersections.json').write_text(json.dumps(report,indent=2))
