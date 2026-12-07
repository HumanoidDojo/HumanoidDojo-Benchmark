"""Real contact-driven volume compression, release and video; not a G1 grasp rollout."""
import os;os.environ.setdefault('MUJOCO_GL','egl')
import sys,json,xml.etree.ElementTree as E,subprocess
from pathlib import Path
import numpy as np,mujoco
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.plush_volume import add_volume
from humanoidbench.deformable import Skinner
O=R/'artifacts/deformable_plush';O.mkdir(exist_ok=True)
spec=json.loads((R/'scenes/reference_apartment/deformable.json').read_text())
r=E.fromstring('''<mujoco><option timestep=".00025" integrator="implicitfast"/><visual><global offwidth="960" offheight="720"/><headlight ambient=".4 .4 .4" diffuse=".7 .7 .7"/></visual><asset/><worldbody><light pos="0 -1 2"/><geom type="plane" size="2 2 .1" rgba=".26 .30 .33 1"/><body name="H_doll_floor" pos="0 0 .002"><freejoint name="plush_root"/><inertial pos="0 0 0" mass=".001" diaginertia="1e-6 1e-6 1e-6"/></body><body name="left" mocap="true" pos="0 -.10 .13"><geom type="box" size=".08 .012 .065" friction="1.1 .01 .001" rgba=".25 .55 .7 .35"/></body><body name="right" mocap="true" pos="0 .10 .13"><geom type="box" size=".08 .012 .065" friction="1.1 .01 .001" rgba=".25 .55 .7 .35"/></body></worldbody></mujoco>''');r.find('option').set('timestep',str(spec.get('timestep',.00025)));add_volume(r,spec);E.ElementTree(r).write(O/'compression.xml')
m=mujoco.MjModel.from_xml_path(str(O/'compression.xml'));d=mujoco.MjData(m);renderer=mujoco.Renderer(m,720,960);cam=mujoco.MjvCamera();mujoco.mjv_defaultCamera(cam);cam.lookat[:]=[0,0,.15];cam.distance=.75;cam.azimuth=35;cam.elevation=-12;opt=mujoco.MjvOption();opt.flexgroup[5]=0
skins=[Skinner(m,k) for k in range(m.nskin)];snapshots={};records=[];qstates=[];times=[]
pipe=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','960x720','-r','20','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p',str(O/'compression_release.mp4')],stdin=subprocess.PIPE)
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',22)
for step in range(round(5/m.opt.timestep)+1):
 t=step*m.opt.timestep;closing=np.clip((t-.5),0,1);release=np.clip((t-3)/.6,0,1);gap=.10-.065*closing*(1-release);d.mocap_pos[:,1]=[-gap,gap];mujoco.mj_step(m,d)
 if step%round(.05/m.opt.timestep)==0:
  mujoco.mj_forward(m,d);verts=skins[0].vertices(d);width=float(np.ptp(verts[:,1]));records.append({'time_s':t,'width_m':width,'contacts':d.ncon});qstates.append(d.qpos.copy());times.append(t)
  renderer.update_scene(d,cam,scene_option=opt);im=Image.fromarray(renderer.render());draw=ImageDraw.Draw(im);draw.rectangle((0,0,960,65),fill='#142d40');phase='REST' if t<.5 else 'CONTACT COMPRESSION' if t<3 else 'RELEASE / RECOVERY';draw.text((20,12),f'{phase} | {t:.2f}s | torso depth {width*100:.1f} cm',font=font,fill='white');pipe.stdin.write(im.tobytes())
  for label,at in [('before',.45),('compressed',2.75),('released',4.8)]:
   if abs(t-at)<.0001:im.save(O/f'{label}.png');snapshots[label]={'qpos':d.qpos.tolist(),'width_m':width}
pipe.stdin.close();assert pipe.wait()==0;renderer.close();warn=sum(w.number for w in d.warning)
assert warn==0 and np.isfinite(d.qpos).all();before=snapshots['before']['width_m'];pressed=snapshots['compressed']['width_m'];released=snapshots['released']['width_m'];assert pressed<before*.8 and released>pressed*1.2
np.savez_compressed(O/'rollout.npz',qpos=np.array(qstates),times=np.array(times));(O/'snapshots.json').write_text(json.dumps(snapshots))
report={'scope':'contact-driven plate compression and release in MuJoCo; not G1 grasp execution or measured cotton calibration','nodes':len(spec['points']),'tetrahedra':len(spec['tetrahedra']),'young_pa':spec['young'],'poisson':spec['poisson'],'timestep_s':m.opt.timestep,'warnings':warn,'torso_depth_before_m':before,'torso_depth_compressed_m':pressed,'torso_depth_released_m':released,'compression_fraction':1-pressed/before,'samples':records};(O/'validation.json').write_text(json.dumps(report,indent=2))
canvas=Image.new('RGB',(1440,360))
for i,name in enumerate(['before','compressed','released']):canvas.paste(Image.open(O/(name+'.png')).resize((480,360)),(i*480,0))
canvas.save(O/'comparison.jpg');print({k:v for k,v in report.items() if k!='samples'})
