"""Versioned model boundary, independent of GR00T, MuJoCo, DDS and scoring.

v1 execution profile: G1 + Dex3 + SONIC latent tokens at 50 Hz. Models with
different action semantics need a controller adapter; arrays are never coerced
from joint targets into latent tokens.
"""
from dataclasses import dataclass
import importlib
from typing import Protocol

import numpy as np

API_VERSION = "g1-policy-v1"
ACTION_SPACE = "sonic_latent_v1"
BODY_JOINT_NAMES = tuple(
    [f"{side}_{joint}_joint" for side in ("left", "right") for joint in
     ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
    + [f"waist_{axis}_joint" for axis in ("yaw", "roll", "pitch")]
    + [f"{side}_{joint}_joint" for side in ("left", "right") for joint in
       ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")])
HAND_JOINT_NAMES = ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")


@dataclass(frozen=True)
class Episode:
    episode_id: str
    scene: str
    task_id: str
    instruction: str
    seed: int


@dataclass(frozen=True)
class Observation:
    """RGB HWC uint8; joint positions radians; quaternion wxyz; times seconds."""
    images: dict
    state: dict
    camera_timestamp_unix_s: float
    received_monotonic_s: float
    episode: Episode


@dataclass(frozen=True)
class ActionChunk:
    """Unbatched float arrays [T,64], [T,7], [T,7], aligned from observation time."""
    motion_token: np.ndarray
    left_hand_joints: np.ndarray
    right_hand_joints: np.ndarray
    action_space: str = ACTION_SPACE
    frequency_hz: float = 50.0

    def validated(self):
        if self.action_space != ACTION_SPACE or self.frequency_hz != 50.0:
            raise ValueError("This controller requires sonic_latent_v1 at 50 Hz")
        fields = {}
        horizon = None
        for name, width in (("motion_token", 64), ("left_hand_joints", 7), ("right_hand_joints", 7)):
            values = np.asarray(getattr(self, name), dtype=np.float32)
            if values.ndim != 2 or values.shape[1] != width or not 1 <= len(values) <= 200:
                raise ValueError(f"{name} must be [T,{width}], 1 <= T <= 200; got {values.shape}")
            if not np.isfinite(values).all():
                raise ValueError(f"{name} contains nonfinite values")
            if horizon is not None and len(values) != horizon:
                raise ValueError("All action fields must have the same horizon")
            horizon = len(values)
            fields[name] = values
        if np.abs(fields["motion_token"]).max() > 1.25:
            raise ValueError("Motion token exceeds the SONIC bound 1.25")
        return ActionChunk(**fields)


@dataclass(frozen=True)
class RTCContext:
    """Optional real-time chunk conditioning, in canonical action units.

    ``previous_actions[0]`` starts at ``request_monotonic_s`` on the same
    50 Hz grid as the outgoing plan. Only genuine remaining actions are
    included: no repeated last action or synthetic padding is a constraint.
    Transport-provided previous arrays are read-only snapshots; a model
    adapter must copy them before any in-place preprocessing.
    The first ``delay_steps`` actions are frozen while inference runs;
    models may use the remaining ``execution_horizon`` as a soft overlap.
    """
    previous_actions: ActionChunk
    delay_steps: int
    request_monotonic_s: float
    prediction_latency_s: float
    previous_chunk_offset_steps: int
    execution_horizon: int
    prefix_attention_schedule: str = "exp"

    def validated(self):
        previous = self.previous_actions.validated()
        horizon = len(previous.motion_token)
        if (isinstance(self.delay_steps, bool) or not isinstance(self.delay_steps, int)
                or not 1 <= self.delay_steps <= self.execution_horizon <= horizon):
            raise ValueError("RTC frozen prefix must fit inside the genuine remaining action horizon")
        if (not np.isfinite([self.request_monotonic_s, self.prediction_latency_s]).all()
                or self.prediction_latency_s < 0 or self.previous_chunk_offset_steps < 0):
            raise ValueError("Invalid RTC timing")
        return self


class RTCPolicy(Protocol):
    """Optional extension: suffix generation must actually condition on context.

    Advertising ``capabilities.rtc=True`` additionally requires predict_rtc;
    transport-side preservation of frozen actions alone is not RTC.
    """
    def predict_rtc(self, observation: Observation, context: RTCContext) -> ActionChunk:
        ...


class Policy(Protocol):
    def reset(self, episode: Episode) -> dict:
        """Clear recurrent state; return model provenance and capabilities."""
        ...

    def predict(self, observation: Observation) -> ActionChunk:
        ...

    def close(self) -> None:
        ...


def load_policy(spec):
    module, separator, name = spec["factory"].partition(":")
    if not separator or not module or not name:
        raise ValueError("policy.factory must be module:function")
    policy = getattr(importlib.import_module(module), name)(dict(spec.get("parameters", {})))
    for method in ("reset", "predict", "close"):
        if not callable(getattr(policy, method, None)):
            raise TypeError(f"Policy is missing {method}()")
    return policy


def observation_from_state(rgb, state, episode, camera_time, received_time):
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("ego_view must be HWC uint8 RGB")
    if not np.isfinite([camera_time, received_time]).all():
        raise ValueError("Observation timestamps must be finite seconds")
    values = {}
    for name, size in (("body_q", 29), ("left_hand_q", 7), ("right_hand_q", 7), ("base_quat", 4)):
        array = np.asarray(state[name], dtype=np.float32)
        if array.shape != (size,) or not np.isfinite(array).all():
            raise ValueError(f"Invalid state field {name}")
        values[name] = array.copy()
    if not .9 < np.linalg.norm(values["base_quat"]) < 1.1:
        raise ValueError("Invalid wxyz base quaternion")
    for name, size in (("body_dq", 29), ("base_ang_vel", 3)):
        if name in state:
            array = np.asarray(state[name], dtype=np.float32)
            if array.shape != (size,) or not np.isfinite(array).all():
                raise ValueError(f"Invalid optional state field {name}")
            values[name] = array.copy()
    return Observation({"ego_view": np.ascontiguousarray(rgb)}, values,
                       float(camera_time), float(received_time), episode)
