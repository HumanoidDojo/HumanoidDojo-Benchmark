"""Validate authored task starts, passive prop settling, and render real MuJoCo previews."""
import os;os.environ.setdefault('MUJOCO_GL','egl')
import sys,json,math,hashlib
from pathlib import Path
import numpy as np,mujoco
from PIL import Image
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.env import SceneEnv,SCENES
from humanoidbench.tasks import catalog,spec
from humanoidbench.controllers.groot_wbc import GrootWBC
from humanoidbench.execution.camera import choose,ignore_robot_for_rays
import argparse
parser=argparse.ArgumentParser();parser.add_argument('--scene',choices=list(SCENES));args=parser.parse_args()
OUT=R/'artifacts/task40_layout_revision';rows=[r for r in json.loads((OUT/'validation.json').read_text()) if r['scene']!=args.scene] if args.scene and (OUT/'validation.json').exists() else []
for scene in ([args.scene] if args.scene else SCENES):
 e=SceneEnv(scene,robot=True);m,d=e.model,e.data;m.vis.global_.fovy=50;c=GrootWBC(e)
 def contacts():
  hits={}
  for ct in d.contact:
   if ct.dist>=-.002:continue
   from humanoidbench.deformable import contact_names
   names=contact_names(m,ct)
   if all(n.startswith('g1_') for n in names):continue
   if any('ankle_roll' in n for n in names) and ct.pos[2]<.08 and abs(ct.frame[2])>.9:continue
   pair=' / '.join(names);hits[pair]=max(hits.get(pair,0),round(-ct.dist*1000,2))
  return hits
 for task in [t for t in catalog() if scene in t['scenes']]:
  tid=task['id'];e.task=spec(scene,tid);assert e.task.get('robot_spawn'),(scene,tid);e.reset();c.reset(initialize_pose=True)
  folder=OUT/f'{scene}_{tid}';folder.mkdir(exist_ok=True);initial=contacts();q0=d.qpos.copy();p0=d.xpos.copy()
  # Real images; never use generated illustrations as simulation evidence.
  oldgroups=m.geom_group.copy();ignore_robot_for_rays(e);eye,target=choose(e);m.geom_group[:]=oldgroups
  cam=mujoco.MjvCamera();mujoco.mjv_defaultCamera(cam);delta=eye-target;cam.lookat[:]=target;cam.distance=np.linalg.norm(delta);cam.azimuth=180+np.degrees(np.arctan2(delta[1],delta[0]));cam.elevation=-np.degrees(np.arctan2(delta[2],np.linalg.norm(delta[:2])))
  e.camera=lambda *a:cam;Image.fromarray(e.render(width=960,height=720)).save(folder/'mujoco.png')
  root=d.xpos[m.body('g1_pelvis').id];obj=d.xpos[m.body(e.task['objects'][0]).id];cam.lookat[:]=(root+obj)/2;cam.lookat[2]=.2;cam.distance=3.6;cam.azimuth=90;cam.elevation=-89
  Image.fromarray(e.render(width=800,height=800)).save(folder/'top.png')
  for _ in range(round(.3/m.opt.timestep)):c.step()
  final=contacts();drifts={n:round(float(np.linalg.norm(d.xpos[m.body(n).id]-p0[m.body(n).id])),4) for n in e.task['objects']}
  info={'scene':scene,'task':tid,'instruction':e.task['instruction'],'source_sha256':e.task['source_sha256'],'initial_penetrations_over_2mm':initial,'after_0_3s_penetrations_over_2mm':final,'task_object_displacement_m':drifts,'finite':bool(np.isfinite(d.qpos).all()),'warnings':sum(w.number for w in d.warning),'robot_spawn':e.task['robot_spawn'],'camera':{'eye':eye.tolist(),'target':target.tolist(),'vertical_fov':50,'strategy':'current_task_geometry_v2'},'validation_scope':'Initial placement and 0.3 s physics settling with WBC balance; not a manipulation success test.'}
  np.savez_compressed(folder/'initial.npz',qpos=q0);(folder/'result.json').write_text(json.dumps(info,ensure_ascii=False,indent=2));rows.append(info);print(scene,tid,'initial',len(initial),'settled',len(final),'drift',drifts,flush=True)
 e.close()
(OUT/'validation.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
