"""Headless USD/MuJoCo consistency checks; no GPU or robot policy required."""
from pathlib import Path
import sys,json,tempfile
import numpy as np
from pxr import Usd,UsdGeom
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.dual_engine import DualEngine
from humanoidbench.env import SCENES
from humanoidbench.tasks import catalog,spec
from humanoidbench.interaction import Interaction
reports=[]
for key in SCENES:
 stage=Usd.Stage.Open(str(R/'isaac_assets'/key/'dual_render.usdc'));engine=DualEngine(key,stage,robot=True);env=engine.env
 row={'scene':key,'tasks':[]}
 for t in catalog():
  if key not in t['scenes']:continue
  env.task=spec(key,t['id']);engine.reset();err=engine.pose_error();assert err['position_m']<1e-5 and err['rotation_rad']<1e-5;row['tasks'].append(t['id'])
 env.task=None;engine.reset();controls=Interaction(env);row['edits']=0
 for mode in ['doors','objects']:
  controls.mode=mode
  for i in range(len(controls.groups[mode])):
   controls.index=i;before=env.data.qpos.copy();controls.edit('O' if mode=='doors' else 'Q');engine.sync();err=engine.pose_error();assert err['position_m']<1e-5 and err['rotation_rad']<1e-5;controls.revert();engine.sync();np.testing.assert_array_equal(before,env.data.qpos);row['edits']+=1
 for _ in range(30):engine.step()
 assert abs(env.data.time-1)<env.model.opt.timestep+1e-9
 row['one_second_physics_time']=float(env.data.time);row['pose_error']=engine.pose_error();assert row['pose_error']['position_m']<1e-5
 with tempfile.TemporaryDirectory() as tmp:
  path=Path(tmp)/'state.npz';env.save_state(path);q=env.data.qpos.copy();engine.reset();env.load_state(path);engine.sync();np.testing.assert_array_equal(q,env.data.qpos);row['save_restore']=True
 if engine.ink:
  env.whiteboard.erased[0]=True;engine.sync();assert engine.ink[0].GetVisibilityAttr().Get()=='invisible';engine.reset();assert engine.ink[0].GetVisibilityAttr().Get()=='inherited';row['whiteboard_visibility_reset']=True
 engine.close();reports.append(row);print(key,'PASS',flush=True)
(R/'artifacts/dual_engine/state_validation.json').write_text(json.dumps({'scene_task_variants':sum(len(r['tasks']) for r in reports),'results':reports,'autonomous_policy_tested':False},indent=2))
