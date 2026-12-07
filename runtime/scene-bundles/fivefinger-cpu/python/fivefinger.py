"""Explicit local scene/reset/tactile API. No host paths, downloads or policy control."""
from pathlib import Path
import json
import numpy as np
import mujoco
from contact_depth import ContactDepth

ROOT=Path(__file__).resolve().parents[1]
TASKS=('S01','S02','S03','S04')

def load_model(task,format='mjb'):
    if task not in TASKS or format not in ('mjb','xml'):
        raise ValueError('Expected S01-S04 and mjb/xml')
    p=ROOT/'scenes'/task/('model.mjb' if format=='mjb' else 'scene.xml')
    return mujoco.MjModel.from_binary_path(str(p)) if format=='mjb' else mujoco.MjModel.from_xml_path(str(p))

def restore(model,data,task,trial):
    if task not in TASKS or type(trial) is not int or not 0<=trial<20:
        raise ValueError('Expected task S01-S04 and trial 0-19')
    if model.nu!=69:
        raise ValueError('Expected G1 body29 + two Wuji20 hands')
    with np.load(ROOT/'scenes'/task/f'initial-{trial:02d}.npz',allow_pickle=False) as z:
        if 'integration' not in z:raise ValueError('Missing integration state')
        for key in z.files:
            if key=='integration':continue
            if not key.startswith('model.'):raise ValueError('Unsupported state field '+key)
            field=key.removeprefix('model.');dst=getattr(model,field)
            if not isinstance(dst,np.ndarray) or dst.shape!=z[key].shape or not np.isfinite(z[key]).all():
                raise ValueError('Invalid model state '+key)
            dst[:]=z[key]
        state=z['integration']
        if state.shape!=(mujoco.mj_stateSize(model,mujoco.mjtState.mjSTATE_INTEGRATION),) or not np.isfinite(state).all():
            raise ValueError('Invalid integration state')
        mujoco.mj_setConst(model,data)
        mujoco.mj_setState(model,data,state,mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(model,data)
    return json.loads((ROOT/'scenes'/task/f'case-{trial:02d}.json').read_text())

def tactile_sensor(model,data,task,rate=30):
    if task not in TASKS or rate not in (30,50):raise ValueError('Unsupported task or rate')
    return ContactDepth(model,data,ROOT/'contracts'/task/f'{rate}hz.json')
