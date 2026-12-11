"""S02 deployment paths and the explicit Wuji observation/action contract."""
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
TELEOP = HERE.parent / 'teleop'
JOB = ROOT / 'outputs/s02_wuji104_groot17_h64_recipe40k_bs128_20261123'
MODEL = JOB / 'checkpoints/checkpoint-40000'
CODE = JOB / 'code'
POLICY_PYTHON = Path('/home/ale4638/workspace/huangyucheng/Psi0/.venv-psi/bin/python')
SIM_PYTHON = Path('/home/wbc/projects/humanoidbench/.venv/bin/python')
ISAAC_PYTHON = ROOT / 'outputs/i01_day40_psi0_20261107/isaac6-env/bin/python'
STATE = dict(left_leg=6,right_leg=6,waist=3,left_arm=7,right_arm=7,left_hand=20,right_hand=20,projected_gravity=3)
ACTION = dict(motion_token=64,left_hand_joints=20,right_hand_joints=20)
TASK = 'Pinch a bamboo skewer, lift its sausage off the grill, place it in the foil tray on the right and release.'

def observation(rgb, state):
    state=np.asarray(state,dtype=np.float32)
    if state.shape!=(72,) or not np.isfinite(state).all():raise ValueError('Expected finite state72')
    if rgb.shape!=(480,640,3) or rgb.dtype!=np.uint8:raise ValueError('Expected RGB uint8 480x640')
    result={};start=0
    for key,n in STATE.items():result[key]=state[None,None,start:start+n];start+=n
    return dict(video={'ego_view':rgb[None,None]},state=result,
                language={'annotation.human.task_description':[[TASK]]})

def action_chunk(actions):
    arrays=[np.asarray(actions[k],dtype=np.float32) for k in ACTION]
    if any(a.shape!=(1,64,n) for a,n in zip(arrays,ACTION.values())):raise ValueError('Expected horizon64 / action104')
    result=np.concatenate(arrays,axis=-1)[0]
    if not np.isfinite(result).all():raise ValueError('Nonfinite policy action')
    return result
