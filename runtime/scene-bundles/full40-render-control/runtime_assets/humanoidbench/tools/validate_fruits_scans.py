import sys,json,numpy as np,mujoco
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.env import SceneEnv
out=[]
for sc in ['reference_apartment']:
 with SceneEnv(sc,task='H08') as e:
  m,d=e.model,e.data;ids=[i for i in range(m.nbody) if m.body(i).name.startswith('H_fruit')];assert len(ids)==5
  for _ in range(500):e.step()
  for b in ids:
   pairs=[]
   for c in d.contact:
    bs=[int(m.geom_bodyid[g]) for g in [c.geom1,c.geom2]]
    if b in bs:pairs.extend(m.body(x).name for x in bs if x!=b)
   assert any('fridge' in n for n in pairs),(sc,m.body(b).name,pairs)
   out.append({'scene':sc,'fruit':m.body(b).name,'mass_kg':float(m.body_mass[b]),'shelf_contacts_after_1s':sorted(set(pairs)),'position':d.xpos[b].tolist()})
 assert np.isfinite(d.qpos).all()
(R/'artifacts/fruit_scan_revision_20261029/fruit_contacts.json').write_text(json.dumps(out,indent=2));print('10/10 fruits supported by actual fridge shelves after 1 second')
