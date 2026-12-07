"""Frozen full40 loading/restoration, preserved from the source runtime."""
import hashlib,json,sys
from pathlib import Path
B=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(B/'runtime_assets/tools'),str(B/'runtime_assets/humanoidbench'),str(B/'runtime/guobench/vendor/boxlift/tools')]
def file_sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for c in iter(lambda:f.read(8<<20),b''):h.update(c)
 return h.hexdigest()
def load_environment(task):
    import copy
    import mujoco as mj
    import numpy as np
    from humanoidbench.env import SceneEnv
    from humanoidbench.magnetic_board import MagneticBoard
    from humanoidbench.whiteboard import Whiteboard
    if file_sha(task['model']) != task['model_sha256']:
        raise ValueError('Compiled dynamics model checksum mismatch')
    env = SceneEnv.__new__(SceneEnv)
    env.scene = task['scene']
    env.robot = True
    env.task = copy.deepcopy(task['task'])
    env.model_path = Path(task['model'])
    env.model = mj.MjModel.from_binary_path(task['model'])
    env.data = mj.MjData(env.model)
    if not np.isclose(env.model.opt.timestep, 0.002, atol=1e-12, rtol=0):
        raise ValueError('Physics timestep differs from admitted 0.002s')
    env.size = task['size']
    env.catalog = task['interaction_catalog']
    env.magnet = MagneticBoard(env.model)
    env.whiteboard = Whiteboard(env.model)
    env._renderer = None
    env._resolution = None
    env.layout_deleted = set()
    env.camera_id = int(task['camera_id'])
    if env.model.ncam < 1:
        raise ValueError('No admitted ego camera')
    env.options = mj.MjvOption()
    env.options.geomgroup[:] = 1
    env.options.geomgroup[[2, 5]] = 0
    env.options.sitegroup[:] = 0
    env.scene_appearance = {'renderer': 'Isaac Sim RTX', 'model_sha256': task['model_sha256']}
    return env

def restore(env, adapter, case):
    import mujoco as mj
    import numpy as np
    if file_sha(case['path']) != case['sha256']:
        raise ValueError('Frozen initial state checksum mismatch')
    with np.load(case['path'], allow_pickle=False) as packet:
        for name in ('body_pos', 'body_quat', 'geom_pos', 'geom_quat', 'geom_rgba', 'geom_group', 'geom_contype', 'geom_conaffinity'):
            getattr(env.model, name)[:] = packet['model_' + name]
        mj.mj_setConst(env.model, env.data)
        for name in ('qpos', 'qvel', 'act', 'ctrl', 'qacc_warmstart', 'mocap_pos', 'mocap_quat', 'eq_active'):
            getattr(env.data, name)[:] = packet['data_' + name]
        env.whiteboard.reset(env.model)
        env.whiteboard.erased[:] = packet['ink_erased']
        for (erased, gid) in zip(env.whiteboard.erased, env.whiteboard.geoms, strict=True):
            if erased:
                env.model.geom_rgba[gid, 3] = 0
        env.magnet.previous[:] = packet['magnet_previous']
        env.magnet.previous_drag[:] = packet['magnet_previous_drag']
        env.data.time = 0.0
    adapter.hand_targets[:] = env.data.qpos[adapter.qa[29:]]
    adapter.last_command = None
    mj.mj_forward(env.model, env.data)
    if adapter.data is not env.data or adapter.grasp_assist.data is not env.data:
        raise ValueError('Controller references discarded MjData')
def environment(public_task,scenes,trial=0):
 import copy
 from g1_humanoidbench_bridge import SonicAdapter
 mapping=json.loads((B/'task-numbering.json').read_text())['public_to_runtime']
 if public_task not in mapping or trial not in range(20):raise ValueError('Invalid public task/trial')
 native=mapping[public_task];folder=Path(scenes)/native
 spec=json.loads((folder/'task.json').read_text());spec['model']=str(folder/'model.mjb')
 case=copy.deepcopy(spec['cases'][trial]);case['path']=str(folder/f'initial-{trial:02d}.npz')
 env=load_environment(spec);adapter=SonicAdapter(env,B/'runtime_assets/sonic');restore(env,adapter,case)
 return env,adapter,spec,case

def control_step(env,adapter,controller,action78):
 import numpy as np
 action=np.asarray(action78,dtype=np.float64)
 if action.shape!=(78,) or not np.isfinite(action).all():raise ValueError('Expected finite action78: latent64 + Dex3 target14')
 command,diagnostics=controller.step(action[:64],action[64:])
 for _ in range(10):adapter.apply_command(command);env.step();adapter.check()
 return command,diagnostics
