"""HumanoidDojo: explicit frozen-scene SONIC/Wuji control environment."""
from pathlib import Path
from types import SimpleNamespace
import json
import mujoco
import numpy as np
from g1_wuji.scene import WujiAdapter
from sonic_policy_backend import SonicMotionEncoder,SonicPolicyBackend
from magnetic_board import MagneticBoard
from whiteboard import Whiteboard
import fivefinger
B=Path(__file__).resolve().parents[1]
ALIASES={'S01':'ODEN','S02':'S02','S03':'S03','S04':'COFFEE'}
def environment(task,trial=0):
 if task not in ALIASES:raise ValueError('Expected S01..S04')
 model=fivefinger.load_model(task);data=mujoco.MjData(model)
 env=SimpleNamespace(scene='tabletop_grill',model=model,data=data,task=dict(id=ALIASES[task]))
 adapter=WujiAdapter(env,B/'sonic')
 fivefinger.restore(model,data,task,trial)
 adapter.hand_targets[:]=data.ctrl[adapter.hand_ids]
 env.magnet=MagneticBoard(model);env.whiteboard=Whiteboard(model)
 expected=[f'{side}_finger{finger}_joint{joint}' for side in ('left','right') for finger in range(1,6) for joint in range(1,5)]
 actual=[model.joint(int(model.actuator_trnid[i,0])).name for i in adapter.hand_ids]
 if actual!=expected or model.nu!=69:raise ValueError('Body29/Wuji40 channel mismatch')
 if abs(model.opt.timestep-.001)>1e-12:raise ValueError('Expected frozen 1000 Hz physics')
 return env,adapter

def physics_step(env,adapter,command):
 adapter.apply_command(command)
 env.magnet.apply(env.model,env.data)
 mujoco.mj_step(env.model,env.data)
 env.whiteboard.apply(env.model,env.data)
 adapter.check()

def state72(env,adapter):
 gravity=env.data.xmat[adapter.pelvis].reshape(3,3).T@np.array([0.,0.,-1.])
 state=np.r_[env.data.qpos[adapter.qa],env.data.qpos[adapter.hand_qa],gravity].astype(np.float32)
 if state.shape!=(72,) or not np.isfinite(state).all():raise ValueError('Invalid Wuji state72')
 return state

def control_step(env,adapter,controller,action104):
 """One 50 Hz action: SONIC latent64 + left/right Wuji position targets40."""
 action=np.asarray(action104,dtype=np.float64)
 if action.shape!=(104,) or not np.isfinite(action).all():raise ValueError('Expected finite action104')
 command,diagnostics=controller.step(action[:64],np.zeros(14))
 adapter.hand_targets[:]=np.clip(action[64:],*env.model.actuator_ctrlrange[adapter.hand_ids].T)
 for _ in range(20):physics_step(env,adapter,command)
 return command,diagnostics
