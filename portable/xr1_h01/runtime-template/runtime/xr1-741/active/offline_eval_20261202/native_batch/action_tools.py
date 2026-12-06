"""Numerical transforms kept separate from model loading for CPU verification."""

import numpy as np


def control_actions(actions, native_rate_hz, expected_horizon):
    actions = np.asarray(actions, dtype=np.float32)
    if actions.shape != (expected_horizon, 78) or not np.isfinite(actions).all():
        raise ValueError(f"Expected finite physical actions ({expected_horizon}, 78), got {actions.shape}")
    # Zero-order hold in simulated time; never run 30Hz actions at 50Hz.
    # E.g. a 30-step 30Hz chunk spans one second -> 50 SONIC control ticks.
    ticks = expected_horizon * 50 // native_rate_hz
    indices = np.arange(ticks, dtype=np.int64) * native_rate_hz // 50
    return actions[indices]


def min_max_inverse(normalized, stats):
    normalized = np.asarray(normalized, dtype=np.float32)
    low, high = (np.asarray(stats[key], dtype=np.float32) for key in ("min", "max"))
    if low.shape != (78,) or high.shape != (78,) or np.any(high < low):
        raise ValueError("Invalid StarVLA 78-dimensional min/max statistics")
    if not np.isfinite(low).all() or not np.isfinite(high).all():
        raise ValueError("Nonfinite action normalization statistics")
    # Match UnitreeG1SonicDataConfig's min_max inverse, including constant
    # channels. The generic StarVLA helper thresholds channel 6 as a gripper;
    # here it is a continuous SONIC latent and must retain its value.
    return (normalized + 1) * 0.5 * (high - low) + low
