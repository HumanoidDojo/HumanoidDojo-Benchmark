from pathlib import Path
import json,os,numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CODE=HERE/'code'
SCENES=Path(os.environ.get('XR1_SCENES',str(HERE/'scenes')))
TELEOP=ROOT/'scenes/retail_unified/teleop'
POLICY_PYTHON=Path(os.environ.get('XR1_PYTHON',str(HERE.parent/'gripper_fourmodel_smoke_20261202/.venv-xr1/bin/python')))
SIM_PYTHON=Path(os.environ.get('ISAAC_PYTHON','/home/wbc/projects/humanoidbench/.isaac-venv/bin/python'))
PHYSICS_PYTHON=Path(os.environ.get('HUMANOIDBENCH_PYTHON','/home/wbc/projects/humanoidbench/.venv/bin/python'))
DEFAULT_SIM_RATE={'S02':.5,'S03':.25,'COFFEE':.5,'ODEN':.5}
TASKS=json.loads((HERE/'tasks.json').read_text())
def action_index(frame,origin):
 if frame<origin:raise ValueError('Future observation')
 index=frame-origin
 if index>=30:raise TimeoutError('Policy chunk expired')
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


def evaluation_condition(task):
 config=json.loads((SCENES/task/'config.json').read_text())
 profile=config.get('collision_profile') or {}
 return dict(scene_root=str((SCENES/task).resolve()),collision_profile=profile.get('id','archived_training'),
  training_physics_identical=profile.get('training_physics_identical',True),
  model_sha256=profile.get('evaluation_model_sha256'),
  passive_initial_dynamics_zeroed=profile.get('passive_initial_velocity_and_warmstart_zeroed',False))

PUBLIC_TASK={'ODEN':'S01','S02':'S02','S03':'S03','COFFEE':'S04'}
TASK_ALIASES={v:k for k,v in PUBLIC_TASK.items()}
DEFAULT_TASK_ORDER=['ODEN']
def normalize_task(value):
 return TASK_ALIASES.get(value.upper(),value.upper())
