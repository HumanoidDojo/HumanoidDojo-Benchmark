"""Physics parameter and passive layout audit. Not a manipulation success benchmark."""
import os;os.environ.setdefault('MUJOCO_GL','egl')
import sys,json
from pathlib import Path
import numpy as np,mujoco
from PIL import Image
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.env import SceneEnv
from humanoidbench.execution.geometry import Geometry
O=R/'artifacts/storage_products_revision';O.mkdir(exist_ok=True);report={}
import argparse
parser=argparse.ArgumentParser();parser.add_argument('--scene');args=parser.parse_args()
for scene in ([args.scene] if args.scene else ['factory','retail','office','reference_apartment']):
 with SceneEnv(scene) as e:
  m,d=e.model,e.data;g=Geometry(e);coll=(m.geom_contype!=0)|(m.geom_conaffinity!=0)
  assert np.isfinite(m.body_mass).all() and np.isfinite(m.geom_friction).all()
  assert np.min(m.geom_friction[coll,0])>=1.099
  dyn=np.unique(m.jnt_bodyid);assert (m.body_mass[dyn]>0).all()
  row={'dynamic_bodies':len(dyn),'minimum_sliding_friction':float(np.min(m.geom_friction[coll,0])),'dynamic_mass_range_kg':[float(m.body_mass[dyn].min()),float(m.body_mass[dyn].max())]}
  cat=json.loads((R/'scenes'/scene/'interaction_catalog.json').read_text())['movable'];ids=[x['body'] for x in cat if x.get('asset') in ['carton','product_box','cushion']]
  before={n:d.xpos[m.body(n).id].copy() for n in ids}
  for _ in range(1000):e.step()
  row['passive_drift_m']={n:float(np.linalg.norm(d.xpos[m.body(n).id]-p)) for n,p in before.items()};row['warnings']=sum(w.number for w in d.warning);assert np.isfinite(d.qpos).all() and row['warnings']==0
  if scene=='factory':
   assert mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'PALLET_extra_0')==-1
   lo,hi=g.bounds('S20');assert abs(hi[2]-.284)<.003
   row['pallet_deck_m']=float(hi[2]);row['shelf_counts']={}
   for rack in ['F02','F04','S23']:
    lo,hi=g.bounds(rack);counts=[0]*4
    for n in ids:
     p=d.xpos[m.body(n).id]
     if np.all(p[:2]>lo[:2]) and np.all(p[:2]<hi[:2]):counts[int(np.argmin(np.abs(np.array([.15,.75,1.35,1.95])-p[2])))]+=1
    row['shelf_counts'][rack]=counts
   assert row['shelf_counts']=={'F02':[12,2,12,12],'F04':[12,12,12,12],'S23':[8,8,8,8]},row
   assert max(row['passive_drift_m'].values())<.015,row
  Image.fromarray(e.render(width=1200,height=900)).save(O/f'{scene}.png');report[scene]=row
(O/'physics_validation.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:{x:y for x,y in v.items() if x!='passive_drift_m'} for k,v in report.items()},indent=2))
