"""Persist spatial reset evidence once per case, outside real-time transport."""
import hashlib
import copy
import json
import os
from pathlib import Path
import re

import mujoco
import numpy as np


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                         encoding='utf-8')
    os.replace(temporary, path)


def save_case(env, manifest, output_dir):
    """Save a complete initial integration state and the resolved reset manifest."""
    case_id = str(manifest['case_id'])
    if not re.fullmatch(r'[A-Za-z0-9_.-]{1,160}', case_id) or case_id in ('.', '..'):
        raise ValueError('Invalid spatial randomization case identifier')
    folder = Path(output_dir).resolve() / 'randomization' / case_id
    # A repeated master seed can reproduce the same case_id after restart.
    # Never replace evidence already referenced by another run or dataset.
    folder.mkdir(parents=True, exist_ok=False)
    state_path = folder / 'initial_state.npz'
    state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(env.model, state_spec), dtype=float)
    mujoco.mj_getState(env.model, env.data, state, state_spec)
    temporary = state_path.with_suffix('.npz.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, state=state, state_spec=int(state_spec),
                            qpos=env.data.qpos, qvel=env.data.qvel, ctrl=env.data.ctrl,
                            time=np.array(env.data.time),
                            magnetic_previous=env.magnet.previous,
                            magnetic_previous_drag=env.magnet.previous_drag,
                            ink_erased=env.whiteboard.erased,
                            scene=np.array(env.scene), task=np.array(env.task['id']),
                            robot=np.array(bool(env.robot)),
                            model_nq=env.model.nq, model_nv=env.model.nv,
                            model_nu=env.model.nu)
    os.replace(temporary, state_path)
    manifest.update(manifest_path=str(folder / 'manifest.json'),
                    initial_state_path=str(state_path),
                    initial_state_sha256=hashlib.sha256(state_path.read_bytes()).hexdigest(),
                    physics_profile=copy.deepcopy(env.task.get('physics_profile', {})),
                    local_override_status=copy.deepcopy(env.task.get('local_override_status', {'status': 'none'})),
                    cart_structure_overrides=copy.deepcopy(env.task.get('cart_structure_overrides', {})),
                    scene_appearance=copy.deepcopy(getattr(env, 'scene_appearance', {'profile': 'original'})),
                    mujoco_version=mujoco.__version__)
    atomic_json(folder / 'manifest.json', manifest)
    env.spatial_randomization = manifest
    return case_summary(manifest)


def case_summary(manifest):
    """The six small fields that bind capture episodes to full reset evidence."""
    return {key: manifest[key] for key in ('case_id', 'episode_seed', 'profile',
                                          'manifest_path', 'initial_state_path',
                                          'config_sha256')}
