"""Run actual WBC balance prerequisites for all task initial states, not task rollouts."""
from pathlib import Path
import sys,json,hashlib,datetime,html
import numpy as np
import mujoco
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.env import SceneEnv,SCENES
from humanoidbench.tasks import catalog,spec
from humanoidbench.controllers.groot_wbc import GrootWBC
OUT=R/'artifacts/task40_wbc_batch';OUT.mkdir(parents=True,exist_ok=True)
results=[]
for scene in SCENES:
 with SceneEnv(scene,robot=True) as e:
  c=GrootWBC(e)
  for task in catalog():
   if scene not in task['scenes']:continue
   name=f'{scene}_{task["id"]}';record={'id':task['id'],'scene':scene,'instruction':task['instruction'],'full_task_status':'NOT_EXECUTED','task_success':None,'scope':'8s WBC balance prerequisite only; no manipulation or navigation','required_stages':task['stages'],'reason':'No complete task controller and evaluator implemented','external_support':False,'runtime_pose_commands':False,'timestamp_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
   qs=[];vs=[];times=[];rows=[]
   try:
    e.task=spec(scene,task['id']);e.reset();c.set_velocity(0,0,0);c.reset(initialize_pose=True);m,d=e.model,e.data
    record['model_sha256']=hashlib.sha256(e.xml_path.read_bytes()).hexdigest();record['initialization']='authored task props, default robot spawn, WBC nominal joints and sole height initialization'
    start=d.xpos[c.pelvis].copy();minz=float(start[2]);minup=1.;failure=None
    for k in range(round(8/m.opt.timestep)):
     c.step();mujoco.mj_forward(m,d)
     z=float(d.xpos[c.pelvis,2]);up=float(d.xmat[c.pelvis].reshape(3,3)[2,2]);minz=min(minz,z);minup=min(minup,up)
     if k%20==0:
      qs.append(d.qpos.copy());vs.append(d.qvel.copy());times.append(float(d.time));rows.append({'t':float(d.time),'pelvis_z':z,'upright':up})
     if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():failure='nonfinite state';break
     if z<.45 or up<.5:failure='fall threshold';break
     if any(w.number for w in d.warning):failure='MuJoCo solver warning';break
    record.update(balance_passed=failure is None,balance_failure=failure,sim_seconds=float(d.time),minimum_pelvis_z=minz,minimum_upright=minup,root_displacement=(d.xpos[c.pelvis]-start).tolist(),solver_warnings={str(i):int(w.number) for i,w in enumerate(d.warning) if w.number},samples=rows)
   except Exception as exc:record.update(balance_passed=False,balance_failure=f'{type(exc).__name__}: {exc}')
   np.savez_compressed(OUT/f'{name}.npz',qpos=qs,qvel=vs,time=times)
   (OUT/f'{name}.json').write_text(json.dumps(record,ensure_ascii=False,indent=2));results.append(record)
   (OUT/'results.json').write_text(json.dumps({'logical_tasks':40,'variants_tested':len(results),'balance_passed':sum(x['balance_passed'] for x in results),'balance_failed':sum(not x['balance_passed'] for x in results),'full_tasks_executed':0,'results':results},ensure_ascii=False,indent=2))
   print(name,record['balance_passed'],record.get('sim_seconds'),record.get('balance_failure'),flush=True)
print('FINISHED',len(results),flush=True)
