from pathlib import Path
import json,hashlib
import mujoco
root=Path(__file__).resolve().parent
results=[]
for scene in ['office','retail','factory','reference_apartment']:
 folder=root/'scenes'/scene
 for fn in ['scene.xml','scene_g1.xml']:
  model=mujoco.MjModel.from_xml_path(str(folder/fn));data=mujoco.MjData(model);mujoco.mj_forward(model,data)
  catalog=json.loads((folder/'interaction_catalog.json').read_text(encoding='utf8'))
  for item in catalog['openable']:
   assert mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,item['joint'])>=0,item
   if item.get('handle_site'):assert mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SITE,item['handle_site'])>=0,item
  hands=sum('g1_' in (mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_JOINT,j) or '') and '_hand_' in (mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_JOINT,j) or '') for j in range(model.njnt))
  if fn=='scene_g1.xml':assert hands==14,('Dex3 joints',hands)
  r={'scene':scene,'file':fn,'loaded':True,'bodies':model.nbody,'joints':model.njnt,'dex3_hand_joints':hands,'sha256':hashlib.sha256((folder/fn).read_bytes()).hexdigest()};results.append(r);print(scene,fn,'OK',flush=True)
(root/'reports').mkdir(exist_ok=True);(root/'reports/package_load_check.json').write_text(json.dumps({'mujoco':mujoco.__version__,'models':results},indent=2),encoding='utf8')
