"""Exercise actual MuJoCo plush response and USD synchronization, not grasp success."""
import os;os.environ.setdefault('MUJOCO_GL','egl')
import sys,json,subprocess
from pathlib import Path
import numpy as np,mujoco
from PIL import Image
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.env import SceneEnv
from humanoidbench.execution.geometry import Geometry
from humanoidbench.dual_engine import DualEngine
from pxr import Usd
O=R/'artifacts/compliant_plush';O.mkdir(exist_ok=True)
rows=[]
def angle(m,d,j):
 q=d.qpos[m.jnt_qposadr[j]:m.jnt_qposadr[j]+4];return float(2*np.arccos(np.clip(abs(q[0]),0,1)))
for scene in ('reference_apartment'):
 row={'scene':scene,'dolls':[]}
 with SceneEnv(scene,task='H06') as e:
  m,d=e.model,e.data;g=Geometry(e)
  for n in ('H_doll_bed','H_doll_floor','H_doll_large','H_doll_small'):
   ids=[i for i in range(m.nbody) if m.body(i).name==n or m.body(i).name.startswith(n+'_soft_')];js=[j for j in range(m.njnt) if m.joint(j).name.startswith(n+'_soft_')]
   assert len(ids)==6 and len(js)==5 and all(m.jnt_type[j]==mujoco.mjtJoint.mjJNT_BALL for j in js)
   assert all(np.allclose(m.geom_friction[i],[1.1,.01,.001]) for i in g.ids(n))
   row['dolls'].append({'body':n,'segments':len(ids),'joints':len(js),'mass_kg':float(sum(m.body_mass[i] for i in ids))})
  before={x['body']:d.xpos[m.body(x['body']).id].copy() for x in row['dolls']}
  for _ in range(500):e.step()
  row['passive_displacement_m']={n:float(np.linalg.norm(d.xpos[m.body(n).id]-p)) for n,p in before.items()};row['floor_up_z']=float(d.xmat[m.body('H_doll_floor').id].reshape(3,3)[2,2]);assert row['floor_up_z']>.97,row
  assert np.isfinite(d.qpos).all() and sum(w.number for w in d.warning)==0
  # Give the grounded doll the same horizontal speed with/without its authored friction.
  distances=[]
  original=m.geom_friction.copy()
  for friction in (True,False):
   m.geom_friction[:]=original;e.reset();ids=g.ids('H_doll_floor')
   if not friction:m.geom_friction[ids]=0
   b=m.body('H_doll_floor').id;j=m.body_jntadr[b];d.qvel[m.jnt_dofadr[j]]=0.25;p=d.xpos[b].copy()
   for _ in range(250):e.step()
   distances.append(float(np.linalg.norm(d.xpos[b,:2]-p[:2])))
  m.geom_friction[:]=original;row['slide_distance_m']={'authored':distances[0],'zero_plush_friction':distances[1]};assert distances[0]<distances[1]*.7,(scene,distances)
 # Actual generalized torque, then unload; zero gravity isolates compliance from floor loads.
 stage=Usd.Stage.Open(str(R/'isaac_assets'/scene/'dual_render.usdc'));engine=DualEngine(scene,stage,task='H06');e=engine.env;m,d=e.model,e.data;m.opt.gravity[:]=0
 j=m.joint('H_doll_floor_soft_arm_right_joint').id;v=m.jnt_dofadr[j];angles=[];errors=[]
 b=m.body('H_doll_floor').id;cam=mujoco.MjvCamera();mujoco.mjv_defaultCamera(cam);cam.lookat[:]=d.xpos[b]+[0,0,.23];cam.distance=1.25;cam.azimuth=320;cam.elevation=-25;e.camera=lambda *a:cam
 record=scene=='three_bedroom_v10'
 if record:
  movie=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-vcodec','rawvideo','-pix_fmt','rgb24','-s','800x600','-r','25','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p',str(O/'plush_response.mp4')],stdin=subprocess.PIPE)
 for frame in range(75):
  d.qfrc_applied[:]=0
  if 10<=frame<25:d.qfrc_applied[v+1]=.06
  for _ in range(20):e.step()
  engine.sync();angles.append(angle(m,d,j));errors.append(engine.pose_error()['rotation_rad'])
  if record:
   im=e.render(width=800,height=600)
   from PIL import ImageDraw
   pic=Image.fromarray(im);draw=ImageDraw.Draw(pic);draw.rectangle((0,0,800,40),fill=(25,30,35));draw.text((12,12),'MuJoCo | zero gravity torque test | '+('REST' if frame<10 else 'LOAD: 0.06 Nm' if frame<25 else 'RELEASE / SPRING RETURN'),fill='white');im=np.asarray(pic);movie.stdin.write(im.tobytes())
   if frame in (0,24,74):Image.fromarray(im).save(O/('rest.png' if frame==0 else 'loaded.png' if frame==24 else 'recovered.png'))
 if record:movie.stdin.close();assert movie.wait()==0
 row['torque_response']={'peak_deg':float(np.degrees(max(angles))),'final_deg':float(np.degrees(angles[-1])),'max_usd_rotation_error_rad':max(errors)}
 assert max(angles)>.1 and angles[-1]<max(angles)*.25,row
 assert max(errors)<1e-5 and np.isfinite(d.qpos).all()
 engine.close();rows.append(row);print(json.dumps(row),flush=True)
(O/'validation.json').write_text(json.dumps(rows,indent=2))
