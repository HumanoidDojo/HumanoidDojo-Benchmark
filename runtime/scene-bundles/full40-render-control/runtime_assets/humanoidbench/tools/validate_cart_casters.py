"""Caster joint audit and isolated force-driven rolling test (not G1 execution)."""
import sys,json,copy
from pathlib import Path
import numpy as np,mujoco,xml.etree.ElementTree as ET
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
p=R/'scenes/factory/scene.xml';report=[]
for name in ['F05','F06']:
 for direction in [(1.,0.),(0.,1.)]:
  xml=ET.parse(p).getroot();world=xml.find('worldbody');cart=copy.deepcopy(world.find(f"body[@name='{name}']"));floor=copy.deepcopy(world.find("body[@name='Architecture']"))
  for child in list(floor):
   if child.tag!='geom' or child.get('name')!='factory_c0':floor.remove(child)
  for child in list(world):world.remove(child)
  floor.find('geom').set('size','40 40 .08')
  world.extend([floor,cart])
  for tag in ['equality','actuator','sensor','keyframe']:
   elem=xml.find(tag)
   if elem is not None:xml.remove(elem)
  contact=xml.find('contact')
  if contact is not None:
   for pair in list(contact):
    if not all(pair.get(k,'').startswith(name) for k in ['body1','body2']):contact.remove(pair)
  for elem in xml.iter():
   if elem.get('file'):elem.set('file',str((p.parent/elem.get('file')).resolve()))
  m=mujoco.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'));d=mujoco.MjData(m);mujoco.mj_forward(m,d)
  indices=[]
  for i in range(4):
   for suffix in ['_swivel_joint','_joint']:
    j=m.joint(f'{name}_wheel_{i}{suffix}').id;assert not m.jnt_limited[j];indices.append(m.jnt_qposadr[j])
  for _ in range(250):mujoco.mj_step(m,d)
  start=d.xpos[m.body(name).id].copy();q0=d.qpos[indices].copy()
  for _ in range(2500):
   d.xfrc_applied[m.body(name).id,:2]=np.array(direction)*20
   mujoco.mj_step(m,d)
  delta=d.xpos[m.body(name).id]-start;swivels=np.abs(d.qpos[indices][::2]-q0[::2]);rolls=np.abs(d.qpos[indices][1::2]-q0[1::2])
  row=dict(cart=name,force_xy_N=(np.array(direction)*20).tolist(),displacement_m=delta.tolist(),swivel_radians=swivels.tolist(),rolling_radians=rolls.tolist(),finite=bool(np.isfinite(d.qpos).all()),warnings=sum(w.number for w in d.warning))
  assert row['finite'] and row['warnings']==0 and np.dot(delta[:2],direction)>.15,row
  assert min(rolls)>.5,row
  assert abs(delta[2])<.03,row
  report.append(row)
for name in ['F05','F06']:
 assert all(max(row['swivel_radians'][i] for row in report if row['cart']==name)>.1 for i in range(4))
out=R/'artifacts/cart_casters';out.mkdir(exist_ok=True);(out/'validation.json').write_text(json.dumps({'scope':'isolated carts on extended floor with original contact material, 20N force at body COM for 5s; not robot task success','results':report},indent=2));print(json.dumps(report,indent=2))
