"""G1 SONIC + Wuji v1: absolute latent64/left20/right20, state72.

The state order is body29, left20, right20, projected_gravity3. There are no
reserved channels. This layout deliberately rejects legacy 43/60/78/80 vectors.
"""
from __future__ import annotations

import numpy as np

ACTION_EPS = 1e-6
ACTION_DIM_SONIC = 104
PROPRIO_DIM_SONIC = STATE_DIM = 72
EMBODIMENT = "g1_sonic_wuji20"
ACTION_PARTS_SONIC = (
    ("motion_token", slice(0, 64)),
    ("left_hand", slice(64, 84)),
    ("right_hand", slice(84, 104)),
)
STATE_GROUPS_SONIC = (
    ("left_leg", slice(0, 6)), ("right_leg", slice(6, 12)),
    ("waist", slice(12, 15)), ("left_arm", slice(15, 22)),
    ("right_arm", slice(22, 29)), ("left_hand", slice(29, 49)),
    ("right_hand", slice(49, 69)), ("projected_gravity", slice(69, 72)),
)
ACTION_OUTPUT_KEYS = (
    ("action.motion_token", slice(0, 64)),
    ("action.left_hand_joints", slice(64, 84)),
    ("action.right_hand_joints", slice(84, 104)),
)


def finite_array(value, shape, name):
    value = np.asarray(value, dtype=np.float32)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"{name}: expected finite {shape}, got {value.shape}")
    return value


def validate_stats_sonic(mean, std, action_length):
    shape = (action_length, ACTION_DIM_SONIC)
    mean = finite_array(mean, shape, "mean")
    std = finite_array(std, shape, "std")
    if np.any(std < 0):
        raise ValueError("std must be nonnegative")
    return mean, std


def validate_quantiles(q01, q99):
    q01 = finite_array(q01, (1, STATE_DIM), "q01")
    q99 = finite_array(q99, (1, STATE_DIM), "q99")
    constant = (q01 == 0) & (q99 == 0)
    if np.any((q99 <= q01) & ~constant):
        raise ValueError("q99 must exceed q01 except constant 0/0 channels")
    return q01, q99


def compose_state_sonic(joint_pos):
    value = np.asarray(joint_pos, dtype=np.float32)
    if value.shape == (STATE_DIM,):
        value = value[None]
    value = finite_array(value, (1, STATE_DIM), "state72")
    if not np.allclose(np.linalg.norm(value[:, 69:72], axis=-1), 1, atol=0.03):
        raise ValueError("projected_gravity must be a unit vector in robot coordinates")
    return value


def state_from_groups(groups):
    state = np.zeros(STATE_DIM, dtype=np.float32)
    for name, slc in STATE_GROUPS_SONIC:
        if name not in groups:
            raise KeyError(f"missing state group: {name}")
        value = np.asarray(groups[name], dtype=np.float32)
        width = slc.stop - slc.start
        if value.ndim < 1 or value.shape[-1] != width or value.size == 0:
            raise ValueError(f"{name}: expected last dimension {width}, got {value.shape}")
        state[slc] = value.reshape(-1, width)[-1]
    return compose_state_sonic(state)[0]


def build_action_mask_sonic(action_length, temporal_mask=None):
    temporal = np.ones(action_length, dtype=np.int32) if temporal_mask is None else np.asarray(temporal_mask)
    if temporal.shape != (action_length,) or not np.isin(temporal, [0, 1]).all():
        raise ValueError("invalid action temporal mask")
    return np.broadcast_to(temporal[:, None], (action_length, ACTION_DIM_SONIC)).astype(np.int32).copy()


def compose_action_sonic(motion_token, left_hand, right_hand, action_length):
    return np.concatenate([
        finite_array(value, (action_length, slc.stop-slc.start), name)
        for (name, slc), value in zip(ACTION_PARTS_SONIC, (motion_token, left_hand, right_hand))
    ], axis=-1)


def normalize_action_parts_sonic(values, mean, std):
    if len(values) != 3:
        raise ValueError("three action parts required")
    return tuple(
        (finite_array(value, (len(mean), slc.stop-slc.start), name) - mean[:, slc]) / (std[:, slc] + ACTION_EPS)
        for (name, slc), value in zip(ACTION_PARTS_SONIC, values)
    )


def split_action_sonic(action):
    action = np.asarray(action, dtype=np.float32)
    if action.ndim < 2 or action.shape[-1] != ACTION_DIM_SONIC or not np.isfinite(action).all():
        raise ValueError(f"expected finite (..., H, 104) action, got {action.shape}")
    return {name: np.ascontiguousarray(action[..., slc]) for name, slc in ACTION_OUTPUT_KEYS}


def fit_prefix(prefix, action_length):
    prefix = np.asarray(prefix, dtype=np.float32)
    if prefix.ndim != 2 or prefix.shape[1] != ACTION_DIM_SONIC or not np.isfinite(prefix).all():
        raise ValueError(f"Wuji action_prefix must be finite (K,104), got {prefix.shape}")
    if len(prefix) >= action_length:
        raise ValueError("action_prefix must leave at least one future action")
    return prefix
