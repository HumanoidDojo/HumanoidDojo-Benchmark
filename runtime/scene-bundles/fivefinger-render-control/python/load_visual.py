from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco,numpy as np
B=Path(__file__).resolve().parents[1]
def load(scene_root):
 root=ET.parse(B/'visualization/scene.xml').getroot()
 for e in root.iter():
  if 'file' in e.attrib:
   prefix,relative=e.get('file').split(':',1)
   base=Path(scene_root) if prefix=='scene' else B/'visualization' if prefix=='visual' else None
   if base is None:raise ValueError('Unknown visual asset root')
   path=(base/relative).resolve(strict=True)
   if not path.is_relative_to(base.resolve()):raise ValueError('Asset escapes explicit root')
   e.set('file',str(path))
 model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'));data=mujoco.MjData(model)
 data.qpos[:]=np.load(B/'visualization/initial_qpos.npy',allow_pickle=False);mujoco.mj_kinematics(model,data)
 return model,data
