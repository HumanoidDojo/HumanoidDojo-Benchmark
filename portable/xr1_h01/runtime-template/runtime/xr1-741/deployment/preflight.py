import sys,json,argparse,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root;dep=root/'runtime/xr1-741/deployment';active=root/'runtime/xr1-741/active'
sys.path.insert(0,str(active/'releases/outcome_compact_v2_20261202'))
from native_worker import paths,load_environment,restore,settle
config=json.loads((dep/'config.json').read_text());paths(config)
import mujoco,numpy as np
from g1_humanoidbench_bridge import SonicAdapter
from sonic_policy_backend import SonicMotionEncoder,SonicPolicyBackend
from camera_profile import apply_camera
from fullspeed import case_seed
asset=json.loads((dep/'assets-manifest.json').read_text())['tasks']['H01'];case=asset['cases'][1]
assert case_seed(config['master_seed'],'H01',1)==6439225613001754760
with load_environment(asset) as env:
 adapter=SonicAdapter(env,Path(config['sonic_root']));restore(env,adapter,case);apply_camera(env,config['camera_overrides']['H01'])
 encoder=SonicMotionEncoder(sonic_root=Path(config['sonic_root']));controller=SonicPolicyBackend(env.model,env.data,adapter,sonic_root=Path(config['sonic_root']))
 assert not adapter.grasp_assist.enabled
 settle(env,adapter,encoder,controller)
 from outcome_physics import Physics
 from scene_queue import RULES
 rule=next(t for t in json.loads(RULES.read_text())['tasks'] if t['id']=='H01')
 phys=Physics(env,rule);phys.measure_contacts();print('Initial scoring facts',phys.facts(None,0)[0])
 old=np.load(root/'runtime/xr1-741/reference/scored-start.npz');diffs={}
 for k in old.files:
  kind,name=k.split('_',1);current=getattr(env.model if kind=='model' else env.data,name)
  diffs[k]={'shape_equal':list(current.shape)==list(old[k].shape),'max_abs':float(np.max(np.abs(current.astype(float)-old[k].astype(float)))) if current.size else 0.0}
 model_diffs={k:v for k,v in diffs.items() if k.startswith('model_') and v['max_abs']>0}
 report={'mujoco':mujoco.__version__,'policy_seed':case_seed(config['master_seed'],'H01',1),'initial_sha256':hashlib.sha256(Path(case['path']).read_bytes()).hexdigest(),'model_sha256':asset['model_sha256'],'stance_s':float(env.data.time),'grasp_assist':adapter.grasp_assist.enabled,'model_diffs':model_diffs,'diffs':diffs,'controller':controller.provenance}
 (root/'runtime/xr1-741/preflight/check.json').write_text(json.dumps(report,indent=2))
 print(json.dumps({k:v for k,v in report.items() if k not in ['controller','diffs']},indent=2));print('qpos_max',diffs['data_qpos'],'qvel_max',diffs['data_qvel'])
