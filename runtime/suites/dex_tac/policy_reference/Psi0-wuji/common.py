from pathlib import Path
import json,os,numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CODE=HERE/'code'
SCENES=HERE/'scenes'
TELEOP=ROOT/'scenes/retail_unified/teleop'
POLICY_PYTHON=Path(os.environ.get('PSI0_PYTHON','/home/ale4638/workspace/huangyucheng/Psi0/.venv-psi/bin/python'))
SIM_PYTHON=Path(os.environ.get('ISAAC_PYTHON','/home/wbc/projects/humanoidbench/.isaac-venv/bin/python'))
PHYSICS_PYTHON=Path(os.environ.get('HUMANOIDBENCH_PYTHON','/home/wbc/projects/humanoidbench/.venv/bin/python'))
TASKS=json.loads((HERE/'tasks.json').read_text())
DEFAULT_SIM_RATE={'S02':1.,'S03':.5,'COFFEE':1.,'ODEN':.5}
def action_index(frame,origin):
 if frame<origin:raise ValueError('Future observation')
 index=(frame-origin)*30//50
 if index>=64:raise TimeoutError('Policy chunk expired')
 return index
def atomic_npz(path,**data):
 path=Path(path);tmp=path.with_suffix('.tmp')
 with tmp.open('wb') as f:np.savez(f,**data)
 tmp.replace(path)
def write_json(path,data):
 path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(path)
def validate_observation(rgb,state):
 if rgb.shape!=(480,640,3) or rgb.dtype!=np.uint8:raise ValueError('Expected RGB uint8 [480,640,3]')
 state=np.asarray(state,np.float32)
 if state.shape!=(72,) or not np.isfinite(state).all():raise ValueError('Expected finite state72')
 return state
