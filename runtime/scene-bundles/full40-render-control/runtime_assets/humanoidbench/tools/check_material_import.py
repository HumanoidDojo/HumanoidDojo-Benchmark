from pathlib import Path
import xml.etree.ElementTree as E
import json
import numpy as np
from humanoidbench import make,SCENES
from humanoidbench.interaction import Interaction
R=Path(__file__).resolve().parents[1]
def signature(e):
 return (e.tag,sorted(e.attrib.items()),(e.text or '').strip(),[signature(x) for x in e if x.tag!='asset'])
report=[]
for key in SCENES:
 for robot in (False,True):
  file='scene_g1.xml' if robot else 'scene.xml'
  before=E.parse(R/'artifacts/materials_before'/key/file).getroot();after=E.parse(R/'scenes'/key/file).getroot()
  assert signature(before)==signature(after),(key,file,'non-material structure changed')
  with make(key,robot=robot) as env:
   c=Interaction(env);checks=0
   for mode in c.groups:
    c.mode=mode
    for i in range(len(c.groups[mode])):
     c.index=i;initial=env.data.qpos.copy()
     assert c.edit('O' if mode=='doors' else 'U')
     assert c.revert();np.testing.assert_allclose(initial,env.data.qpos)
     checks+=1
   report.append({'scene':key,'robot':robot,'non_asset_xml_unchanged':True,'interaction_targets_checked':checks})
   print(key,robot,checks,'OK',flush=True)
(R/'artifacts/material_interaction_validation.json').write_text(json.dumps(report,indent=2))
