"""Shared prop geometry, separate from task goals and active physics regions."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np


CONFIG_PATH = Path(__file__).parent / 'configs/humanoidbench_scene_overrides.json'


def configure_task(scene, row):
    if not CONFIG_PATH.is_file():
        return
    raw = CONFIG_PATH.read_bytes()
    override = json.loads(raw).get(scene)
    if not override:
        return
    compatible = row['source_sha256'] == override['source_sha256']
    row['scene_override_status'] = {
        'status': 'applied' if compatible else 'skipped_source_changed',
        'config_sha256': hashlib.sha256(raw).hexdigest(),
        'override_source_sha256': override['source_sha256'],
        'current_source_sha256': row['source_sha256'],
    }
    if not compatible:
        return
    poses = copy.deepcopy(override.get('reset', {}))
    row['scene_object_poses'] = poses
    # Shared geometry replaces the source revision's initial prop placement.
    # Explicit local task overrides are merged afterward and retain priority.
    row['reset'] = {name: pose for name, pose in row.get('reset', {}).items()
                    if name not in poses}
    row['object_scales'] = {**copy.deepcopy(override.get('object_scales', {})),
                            **copy.deepcopy(row.get('object_scales', {}))}


def profile_reset(row):
    """Evaluate moved background props without making them operation anchors."""
    return {**copy.deepcopy(row.get('scene_object_poses', {})),
            **copy.deepcopy(row.get('reset', {}))}


def apply_model_overrides(root, task):
    # Compile these baseline poses before background free joints are removed.
    # Both free qpos0 and frozen body transforms then use the same placement.
    for name, pose in (task or {}).get('scene_object_poses', {}).items():
        body = root.find(f'worldbody/body[@name="{name}"]')
        if body is None or name.startswith('g1_'):
            raise ValueError(f'Shared pose requires a top-level prop: {name}')
        if set(pose) != {'position', 'quaternion'}:
            raise ValueError(f'Invalid shared pose fields: {name}')
        position = np.asarray(pose['position'], dtype=float)
        quaternion = np.asarray(pose['quaternion'], dtype=float)
        if (position.shape != (3,) or quaternion.shape != (4,)
                or not np.isfinite(position).all() or not np.isfinite(quaternion).all()
                or not np.isclose(np.linalg.norm(quaternion), 1., rtol=0, atol=1e-8)):
            raise ValueError(f'Invalid shared prop pose: {name}')
        body.set('pos', ' '.join(format(float(v), '.17g') for v in position))
        body.set('quat', ' '.join(format(float(v), '.17g') for v in quaternion))
