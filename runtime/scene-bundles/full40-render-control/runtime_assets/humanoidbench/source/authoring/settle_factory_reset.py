from pathlib import Path
import sys,json,xml.etree.ElementTree as E
R=Path(__file__).resolve().parents[2];V=R/'outputs/g1_dex3_indoor';sys.path.insert(0,str(R/'work/mujoco_rebuild/runtime'))
import mujoco as mj,numpy as np
p=V/'scenes/factory/scene.xml';m=mj.MjModel.from_xml_path(str(p));d=mj.MjData(m)
for i in range(5000):mj.mj_step(m,d)
poses={}
for j in range(m.njnt):
 if m.jnt_type[j]!=mj.mjtJoint.mjJNT_FREE:continue
 name=mj.mj_id2name(m,mj.mjtObj.mjOBJ_BODY,int(m.jnt_bodyid[j]))
 if name.startswith('F30_') or name in ['F13','F14','F15']:
  a=m.jnt_qposadr[j];poses[name]=d.qpos[a:a+7].tolist()
for fn in ['scene.xml','scene_g1.xml']:
 path=p.with_name(fn);r=E.parse(path).getroot()
 for name,v in poses.items():
  b=r.find('.//body[@name="'+name+'"]');b.set('pos',' '.join(f'{x:.10g}' for x in v[:3]));b.set('quat',' '.join(f'{x:.10g}' for x in v[3:]))
 E.indent(r);E.ElementTree(r).write(path,encoding='utf-8',xml_declaration=True)
(V/'scenes/factory/settled_initial_poses.json').write_text(json.dumps({'settling_seconds':10,'poses':poses},indent=2),encoding='utf8');print('SAVED_SETTLED_POSES',len(poses),flush=True)
