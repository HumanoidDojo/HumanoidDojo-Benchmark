"""Use passive MuJoCo settling to measure and author supported free-object rest poses."""
import sys,json
from pathlib import Path
import numpy as np,mujoco
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.env import SceneEnv,SCENES
from humanoidbench.tasks import catalog,spec
out={};summary=[]
for scene in SCENES:
 e=SceneEnv(scene);m,d=e.model,e.data;free=[b for b in range(m.nbody) if m.body_jntadr[b]>=0 and m.jnt_type[m.body_jntadr[b]]==mujoco.mjtJoint.mjJNT_FREE]
 out[scene]={'default':{},'resets':{}}
 cases=[None]+[t['id'] for t in catalog() if scene in t['scenes'] and spec(scene,t['id'])['reset']]
 for tid in cases:
  e.task=spec(scene,tid) if tid else None;e.reset();initial=d.xpos.copy()
  for _ in range(350):e.step()
  mujoco.mj_forward(m,d)
  for b in free:
   name=m.body(b).name
   if tid and name not in e.task['reset']:continue
   j=m.body_jntadr[b];a=m.jnt_qposadr[j];pose={'position':d.qpos[a:a+3].tolist(),'quaternion':d.qpos[a+3:a+7].tolist()}
   if tid:out[scene]['resets'].setdefault(tid,{})[name]=pose
   else:out[scene]['default'][name]=pose
   drop=float(initial[b,2]-d.xpos[b,2]);shift=float(np.linalg.norm(initial[b]-d.xpos[b]));summary.append({'scene':scene,'task':tid,'object':name,'drop_m':drop,'shift_m':shift})
 print(scene,'free',len(free),'cases',len(cases),flush=True);e.close()
p=R/'artifacts/task40_detail_revision';(p/'supported_poses.json').write_text(json.dumps(out,indent=2));(p/'support_audit_before.json').write_text(json.dumps(summary,indent=2))
print('drops >5mm',[(x['scene'],x['task'],x['object'],round(x['drop_m'],4)) for x in summary if x['drop_m']>.005],flush=True)
