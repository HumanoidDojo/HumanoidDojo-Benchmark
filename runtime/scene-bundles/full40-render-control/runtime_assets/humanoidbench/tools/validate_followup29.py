"""Measure corrected task semantics, shelf support and physical dimensions."""
import sys,json,os
os.environ.setdefault('MUJOCO_GL','egl')
from pathlib import Path
import mujoco,numpy as np
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.env import SceneEnv
from humanoidbench.execution.plans import program
from humanoidbench.execution.geometry import Geometry
out={}
for sc in ['reference_apartment']:
 with SceneEnv(sc,task='H08') as e:
  m,d=e.model,e.data
  assert mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'H_fruit_shelf')<0
  for _ in range(250):e.step()
  bid=m.body('H_fruit').id;pairs=[]
  for c in d.contact:
   bs=[int(m.geom_bodyid[g]) for g in [c.geom1,c.geom2]]
   if bid in bs:pairs.append([m.body(b).name for b in bs])
  assert any(any('fridge' in n for n in pair) for pair in pairs),pairs
  assert not any(st.get('upright') for st in program(sc,'H06')['steps'] if st['kind'] in ['place','cargo'])
  g=Geometry(e);ids=g.ids('H_trash_pedal');bounds=[g.geom_bounds(i) for i in ids];front=min(lo[1] for lo,hi in bounds);bodyfront=d.xpos[m.body('H_trash').id,1]-.16
  out[sc]={'fruit_contacts':pairs,'fruit_bottom_m':float(d.xpos[bid,2]),'pedal_protrusion_m':float(bodyfront-front),'placed_doll_upright_required':False}
  assert bodyfront-front<.065
with SceneEnv('office',robot=True,task='O10') as e:
 m,d=e.model,e.data;Rmat=d.xmat[m.body('O14').id].reshape(3,3);yaw=e.task['robot_spawn']['yaw'];forward=np.array([np.cos(yaw),np.sin(yaw),0]);dot=abs(float(np.dot(Rmat[:,0],forward)));assert dot>.999
 assert mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'O12')<0
 out['office']={'eraser_long_axis_parallel_dot':dot,'extra_desktop_basket_removed':True}
with SceneEnv('factory',task='I07') as e:
 z=float(e.data.xpos[e.model.body('F08').id,2]);assert .21<z<.24;out['factory']={'I07_box_bottom_m':z}
p=R/'artifacts/task40_followup_20261029/checks.json';p.write_text(json.dumps(out,ensure_ascii=False,indent=2));print(json.dumps(out,ensure_ascii=False,indent=2))
