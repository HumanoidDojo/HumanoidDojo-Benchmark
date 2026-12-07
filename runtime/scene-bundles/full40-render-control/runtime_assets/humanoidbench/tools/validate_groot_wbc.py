from pathlib import Path
import sys,json,argparse
import numpy as np,mujoco
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.env import SceneEnv
from humanoidbench.controllers.groot_wbc import GrootWBC
p=argparse.ArgumentParser();p.add_argument('--scene',default='factory');p.add_argument('--seconds',type=float,default=8);p.add_argument('--walk',type=float,default=0);args=p.parse_args()
out=R/'artifacts/wbc';out.mkdir(exist_ok=True)
with SceneEnv(args.scene,robot=True) as e:
 c=GrootWBC(e);c.reset(initialize_pose=True);m,d=e.model,e.data;start=d.xpos[c.pelvis].copy();rows=[];qs=[];vs=[];ts=[];failed=False
 for k in range(round(args.seconds/m.opt.timestep)):
  if d.time>2:c.set_velocity(args.walk,0,0)
  c.step();mujoco.mj_forward(m,d)
  z=d.xpos[c.pelvis,2];upright=d.xmat[c.pelvis].reshape(3,3)[2,2]
  if k%20==0:rows.append({'time':d.time,'position':d.xpos[c.pelvis].tolist(),'upright':float(upright),'mode':c.mode});qs.append(d.qpos.copy());vs.append(d.qvel.copy());ts.append(d.time)
  if z<.45 or upright<.5 or not np.isfinite(d.qpos).all():failed=True;break
  if k%500==0:print(round(d.time,2),'height',round(z,3),'up',round(upright,3),flush=True)
 name=args.scene+('_walk' if args.walk else '_balance');r={'scene':args.scene,'seconds':float(d.time),'command_forward_m_s':args.walk,'passed':not failed,'pelvis_fixture':False,'external_forces':False,'displacement':(d.xpos[c.pelvis]-start).tolist(),'rows':rows,'scope':'controller standing/walking smoke check; no manipulation task success'}
 (out/f'{name}.json').write_text(json.dumps(r,indent=2));np.savez_compressed(out/f'{name}.npz',qpos=qs,qvel=vs,time=ts);print({k:v for k,v in r.items() if k!='rows'},flush=True)
