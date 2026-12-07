"""In-process, CPU SONIC decoder with the native 50 Hz observation contract.

This module performs neural inference only. It never steps physics, changes
qpos/qvel, or opens DDS, sockets, or hardware interfaces. Apply the returned
219-value packet through SonicAdapter at each 2 ms physics step; call ``step``
once per 20 ms policy tick. The 14 hand targets retain the separate Dex3 path.

The implementation follows the source hashes below, not a guessed 436-D or
1751-D observation layout. Those other model layouts are incompatible here.
"""
from __future__ import annotations

from collections import deque
import copy
import hashlib
from pathlib import Path
import time
from typing import Mapping, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SONIC_ROOT = ROOT / "vendor" / "sonic"
SOURCE_SHA256 = {
    "policy_parameters.hpp": "b9332adf07c2c9b75c9b1e0756e57c7a1c2a890d8bb0aa53c3f1905fb739b791",
    "g1_deploy_onnx_ref.cpp": "75cd7b102abc976c2e694d54d001c93c5a54014c708b232adacce062fb16e1bb",
    "state_logger.cpp": "21532714aed16d7aa0faa5b4e27b5665a5022defe24daeb795b594e92c659dc0",
    "math_utils.hpp": "d85de60b9f2c6a4d26b1380264b172b3380200138173998f2a64660310f3c4d5",
    "unitree_sdk2py_bridge.py": "9873d67aa6b9dcbe2ceba2c9d0a8810ba0e303fbd3fc3a6bcfde24fb111ab3a3",
}
OBSERVATION_FIELDS = (
    ("token_state", 64),
    ("his_base_angular_velocity_10frame_step1", 30),
    ("his_body_joint_positions_10frame_step1", 290),
    ("his_body_joint_velocities_10frame_step1", 290),
    ("his_last_actions_10frame_step1", 290),
    ("his_gravity_dir_10frame_step1", 30),
)
# A hardware/MuJoCo-indexed array selecting the corresponding IsaacLab index.
ISAACLAB_TO_MUJOCO = np.array([
    0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18, 2, 5, 8,
    11, 15, 19, 21, 23, 25, 27, 12, 16, 20, 22, 24, 26, 28,
], dtype=np.int64)
# An IsaacLab-indexed array selecting the corresponding hardware/MuJoCo index.
MUJOCO_TO_ISAACLAB = np.array([
    0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10,
    16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28,
], dtype=np.int64)
DEFAULT_ANGLES = np.array(
    [-.312, 0, 0, .669, -.363, 0] * 2 + [0, 0, 0]
    + [.2, .2, 0, .6, 0, 0, 0] + [.2, -.2, 0, .6, 0, 0, 0],
    dtype=np.float64,
)
# Preserve the literal pi and arithmetic of native policy_parameters.hpp.
_OMEGA = 10 * 2.0 * 3.1415926535
_ARMATURE = np.array([
    .025101925, .025101925, .010177520, .025101925, .003609725, .003609725,
] * 2 + [.010177520, .003609725, .003609725]
    + [.003609725] * 5 + [.00425] * 2
    + [.003609725] * 5 + [.00425] * 2)
_EFFORT = np.array([139, 139, 88, 139, 25, 25] * 2
                   + [88, 25, 25] + [25] * 5 + [5] * 2
                   + [25] * 5 + [5] * 2, dtype=np.float64)
_STIFFNESS = _ARMATURE * _OMEGA * _OMEGA
ACTION_SCALE = .25 * _EFFORT / _STIFFNESS
_GAIN_MULTIPLIER = np.ones(29)
_GAIN_MULTIPLIER[[4, 5, 10, 11, 13, 14]] = 2
# Native arrays kps/kds and MotorCommand fields are float, then DDS is float.
KP = (_STIFFNESS * _GAIN_MULTIPLIER).astype(np.float32).astype(np.float64)
KD = (2.0 * 2 * _ARMATURE * _OMEGA * _GAIN_MULTIPLIER).astype(np.float32).astype(np.float64)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _array(value, size: int, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite ({size},) array")
    return result.copy()


def native_gravity_direction(base_quat_wxyz) -> np.ndarray:
    """Native quat_rotate_d(conjugate(q), (0,0,-1)); no normalization.

    In particular, native zero-padded quaternion (0,0,0,0) gives (0,0,+1).
    Replacing padding with identity or a normalized rotation changes startup.
    """
    q = _array(base_quat_wxyz, 4, "base_quat_wxyz")
    w, v = q[0], -q[1:]
    g = np.array([0.0, 0.0, -1.0])
    return g * (2.0*w*w - 1.0) + np.cross(v, g)*w*2.0 + v*np.dot(v, g)*2.0


def raw_action_to_targets(raw_action29) -> np.ndarray:
    """Native CreatePolicyCommand including float32 q-target conversion."""
    raw = _array(raw_action29, 29, "raw_action29")
    return (DEFAULT_ANGLES + raw[ISAACLAB_TO_MUJOCO] * ACTION_SCALE).astype(np.float32).astype(np.float64)


def targets_to_raw_action(target_q29) -> np.ndarray:
    """Inverse of the unrounded native mapping, useful for an explicit seed.

    Recorded position targets are already float-rounded; inversion cannot
    restore the exact original raw action or missing native history.
    """
    target = _array(target_q29, 29, "target_q29")
    return ((target - DEFAULT_ANGLES) / ACTION_SCALE)[MUJOCO_TO_ISAACLAB]


class SonicPolicyBackend:
    """Native decoder and observation history, independently of transport.

    ``seed_history`` optionally supplies *preceding*, oldest-to-newest native
    logger entries. Each entry has ``body_q_hardware`` (absolute measured29),
    ``body_dq_hardware``, ``base_quat_wxyz``, ``base_ang_vel`` and
    ``last_action_isaaclab`` (raw29 action preceding that entry). It is never
    inferred from action.wbc43. ``initial_last_action`` is the raw action
    preceding the first live tick. Absent that, native startup uses zeros.

    Default history padding matches native StateLogger (zero entries). An
    explicit ``history_initialization='repeat_initial'`` is available for a
    mid-episode diagnostic but is recorded as a different initialization.
    """
    def __init__(self, model, data, adapter, sonic_root=None, *, seed_history=None,
                 initial_last_action=None, history_initialization="native_zero_padding",
                 quantize_dds=True, intra_op_threads=1):
        import onnxruntime as ort
        import yaml

        self.model, self.data, self.adapter = model, data, adapter
        self.sonic_root = Path(sonic_root or DEFAULT_SONIC_ROOT).resolve()
        release = self.sonic_root / "gear_sonic_deploy" / "policy" / "release"
        self.decoder_path = release / "model_decoder.onnx"
        config_path = release / "observation_config.yaml"
        config = yaml.safe_load(config_path.read_text())
        enabled = [entry["name"] for entry in config["observations"] if entry.get("enabled", True)]
        if enabled != [name for name, _ in OBSERVATION_FIELDS]:
            raise ValueError(f"Unsupported SONIC decoder observation configuration: {enabled}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(intra_op_threads)
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(str(self.decoder_path), sess_options=options,
                                           providers=["CPUExecutionProvider"])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if (len(inputs) != 1 or inputs[0].name != "obs_dict" or inputs[0].shape != [1, 994]
                or inputs[0].type != "tensor(float)" or len(outputs) != 1
                or outputs[0].name != "action" or outputs[0].shape != [1, 29]):
            raise ValueError("Expected SONIC obs_dict float32[1,994] -> action[1,29]")
        self.quantize_dds = bool(quantize_dds)
        if history_initialization not in ("native_zero_padding", "repeat_initial"):
            raise ValueError("Unknown history_initialization")
        self.history_initialization = history_initialization
        self.history = deque(maxlen=10)
        self.last_action = (np.zeros(29) if initial_last_action is None
                            else _array(initial_last_action, 29, "initial_last_action"))
        if seed_history is not None:
            for frame in seed_history:
                self.history.append(self._frame_from_seed(frame))
        elif history_initialization == "repeat_initial":
            frame = self._current_frame()
            self.history.extend([{name: value.copy() for name, value in frame.items()} for _ in range(9)])
        self.policy_ticks = 0
        self.previous_time = None
        self.provenance = {
            "backend": "onnxruntime_in_process_cpu", "onnxruntime_version": ort.__version__,
            "providers": self.session.get_providers(), "policy_hz": 50,
            "model_path": str(self.decoder_path), "decoder_sha256": _sha(self.decoder_path),
            "observation_config_sha256": _sha(config_path), "obs_shape": [1, 994],
            "action_shape": [1, 29], "observation_fields": [list(field) for field in OBSERVATION_FIELDS],
            "history_order": "oldest_to_newest_within_each_field",
            "history_initialization": history_initialization,
            "seed_history_count": len(self.history),
            "initial_last_action_source": "explicit" if initial_last_action is not None else "native_zero",
            "quantize_dds_float32": self.quantize_dds, "native_reference_source_sha256": SOURCE_SHA256.copy(),
            "kp29": KP.tolist(), "kd29": KD.tolist(), "default_q29": DEFAULT_ANGLES.tolist(),
            "action_scale29": ACTION_SCALE.tolist(),
            "isaaclab_to_mujoco": ISAACLAB_TO_MUJOCO.tolist(),
            "mujoco_to_isaaclab": MUJOCO_TO_ISAACLAB.tolist(),
            "hands": "independent native SonicAdapter Dex3 position servo",
            "inference_equivalence": "native source semantics; CPU ONNX is not asserted bitwise equal to capture TensorRT",
        }

    def _wire(self, value):
        a = np.asarray(value, dtype=np.float64)
        return a.astype(np.float32).astype(np.float64) if self.quantize_dds else a.copy()

    def _frame(self, body_q, body_dq, quat, angular, last_action):
        q = self._wire(_array(body_q, 29, "body_q_hardware"))
        dq = self._wire(_array(body_dq, 29, "body_dq_hardware"))
        quat = self._wire(_array(quat, 4, "base_quat_wxyz"))
        angular = self._wire(_array(angular, 3, "base_ang_vel"))
        return {"body_q": (q - DEFAULT_ANGLES)[MUJOCO_TO_ISAACLAB],
                "body_dq": dq[MUJOCO_TO_ISAACLAB],
                "base_ang_vel": angular,
                "gravity_dir": native_gravity_direction(quat),
                "last_action": _array(last_action, 29, "last_action_isaaclab")}

    def _frame_from_seed(self, frame: Mapping):
        return self._frame(frame["body_q_hardware"], frame["body_dq_hardware"],
                           frame["base_quat_wxyz"], frame["base_ang_vel"],
                           frame["last_action_isaaclab"])

    def _current_frame(self):
        a, d = self.adapter, self.data
        # Match UnitreeSdk2Bridge.PublishLowState. LowState base IMU is the
        # floating root, not the separate torso IMU. MuJoCo free-joint angular
        # qvel is body-local and the original bridge forwards it unchanged.
        return self._frame(d.qpos[a.qa[:29]], d.qvel[a.va[:29]],
                           d.qpos[a.rootqa+3:a.rootqa+7],
                           d.qvel[a.rootva+3:a.rootva+6], self.last_action)

    @staticmethod
    def _zero_frame():
        return {"body_q": np.zeros(29), "body_dq": np.zeros(29),
                "base_ang_vel": np.zeros(3), "gravity_dir": np.array([0., 0., 1.]),
                "last_action": np.zeros(29)}

    def gather_observation(self, token64):
        """Append the current logger frame and return native float32 obs994.

        Normally use ``step``. Calling this separately advances history, just
        as a native GatherRobotStateToLogger call does.
        """
        token = _array(token64, 64, "token64")
        self.history.append(self._current_frame())
        frames = [self._zero_frame() for _ in range(10-len(self.history))] + list(self.history)
        obs = np.concatenate([token] + [np.concatenate([frame[key] for frame in frames])
                             for key in ("base_ang_vel", "body_q", "body_dq", "last_action", "gravity_dir")])
        if obs.shape != (994,) or not np.isfinite(obs).all():
            raise ValueError("Invalid native SONIC observation")
        return obs.astype(np.float32)

    def infer_observation(self, observation994):
        """Pure decoder evaluation, without changing history or live state."""
        obs = np.asarray(observation994, dtype=np.float32)
        if obs.shape != (994,) or not np.isfinite(obs).all():
            raise ValueError("observation994 must be finite and shape (994,)")
        raw = self.session.run(["action"], {"obs_dict": obs[None]})[0][0]
        return _array(raw, 29, "decoder action")

    def step(self, token64, hand_target14):
        """Return ``(native_packet219, diagnostics)``; no live state writes."""
        hand = self._wire(_array(hand_target14, 14, "hand_target14"))
        obs = self.gather_observation(token64)
        started = time.perf_counter()
        raw = self.infer_observation(obs)
        inference_seconds = time.perf_counter()-started
        target = raw_action_to_targets(raw)
        motors = np.zeros((43, 5), dtype=np.float64)
        motors[:29, 0] = target
        motors[:29, 2] = KP
        motors[:29, 3] = KD
        motors[29:, 0] = hand
        # These hand gains document the native independent servo; Adapter
        # reads only hand q targets and internally applies slew/Kp6/Kd.15/cap.6.
        motors[29:, 2] = 6
        motors[29:, 3] = np.float32(.15)
        packet = np.r_[motors.ravel(), 0., 0., 0., float(self.policy_ticks+1)]
        now = float(self.data.time)
        diag = {
            "policy_tick": self.policy_ticks, "sim_time_s": now,
            "actual_policy_interval_s": None if self.previous_time is None else now-self.previous_time,
            "observation994": obs.copy(), "obs994": obs.copy(), "raw_action29": raw.copy(),
            "target_q29": target.copy(), "hand_target14": hand.copy(),
            "inference_wall_seconds": inference_seconds,
            "history_valid_frames": len(self.history),
            "native_packet219": packet.copy(),
        }
        self.last_action = raw.copy()
        self.previous_time = now
        self.policy_ticks += 1
        return packet, diag

    def close(self):
        """No transport or background process exists to shut down."""
        self.session = None

    def clone(self, *, data=None, adapter=None):
        """Share the immutable ORT session, copy history for a scratch rollout."""
        result = copy.copy(self)
        result.data = self.data if data is None else data
        result.adapter = self.adapter if adapter is None else adapter
        result.history = deque(copy.deepcopy(list(self.history)), maxlen=10)
        result.last_action = self.last_action.copy()
        result.provenance = copy.deepcopy(self.provenance)
        return result


# All enabled fields occupy their native YAML offsets even when a mode leaves
# them zero. Mode 0 requires only the scalar mode, q/dq and anchor orientation
# history. In particular, the enabled root-Z fields are NOT required by mode 0.
ENCODER_FIELDS = (
    ("encoder_mode_4", 4),
    ("motion_joint_positions_10frame_step5", 290),
    ("motion_joint_velocities_10frame_step5", 290),
    ("motion_root_z_position_10frame_step5", 10),
    ("motion_root_z_position", 1),
    ("motion_anchor_orientation", 6),
    ("motion_anchor_orientation_10frame_step5", 60),
    ("motion_joint_positions_lowerbody_10frame_step5", 120),
    ("motion_joint_velocities_lowerbody_10frame_step5", 120),
    ("vr_3point_local_target", 9),
    ("vr_3point_local_orn_target", 12),
    ("smpl_joints_10frame_step1", 720),
    ("smpl_anchor_orientation_10frame_step1", 60),
    ("motion_joint_positions_wrists_10frame_step1", 60),
)


def _quat_mul(a, b):
    # Native Hamilton product, wxyz. Do not silently normalize intermediate
    # quaternions: native rotation-matrix conversion normalizes at the end.
    w, x, y, z = a
    v, i, j, k = b
    return np.array([w*v-x*i-y*j-z*k, w*i+x*v+y*k-z*j,
                     w*j-x*k+y*v+z*i, w*k+x*j-y*i+z*v])


def _quat_conjugate(q):
    return np.asarray(q) * np.array([1., -1., -1., -1.])


def _native_heading(q):
    # calc_heading_d rotates X using the unnormalized quaternion.
    w, x, y, z = q
    heading = np.arctan2(2*(x*y+z*w), 2*w*w-1+2*x*x)
    return np.array([np.cos(heading/2), 0., 0., np.sin(heading/2)])


def _rotation6d(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([1-2*(y*y+z*z), 2*(x*y-w*z),
                     2*(x*y+w*z), 1-2*(x*x+z*z),
                     2*(x*z-w*y), 2*(y*z+w*x)])


class SonicMotionEncoder:
    """Native mode-0 motion encoder: 1762 float32 values -> 64 latent.

    Supply ten future samples at offsets 0,5,...45 of the 50 Hz reference.
    Joint references are absolute, without default-angle subtraction. All
    29 joints must be supplied, including waist and both arms. Mode 0 does not
    encode hand fingers, root XY, or root height; fingers remain independent.

    On the first call the native heading alignment is captured from current
    robot and reference yaw. ``reset_heading`` makes later reference changes
    explicit. Passing ``align_heading=False`` uses already world-aligned
    reference orientations, recorded in provenance rather than silently
    applying another alignment.
    """
    def __init__(self, sonic_root=None, *, quantize_dds=True, intra_op_threads=1,
                 align_heading=True):
        import onnxruntime as ort
        import yaml
        self.sonic_root = Path(sonic_root or DEFAULT_SONIC_ROOT).resolve()
        release = self.sonic_root / "gear_sonic_deploy" / "policy" / "release"
        self.encoder_path = release / "model_encoder.onnx"
        config_path = release / "observation_config.yaml"
        config = yaml.safe_load(config_path.read_text())["encoder"]
        enabled = [entry["name"] for entry in config["encoder_observations"] if entry.get("enabled", True)]
        if enabled != [name for name, _ in ENCODER_FIELDS]:
            raise ValueError(f"Unsupported SONIC encoder observation configuration: {enabled}")
        mode0 = next(mode for mode in config["encoder_modes"] if mode["mode_id"] == 0)
        expected_required = {"encoder_mode_4", "motion_joint_positions_10frame_step5",
                             "motion_joint_velocities_10frame_step5", "motion_anchor_orientation_10frame_step5"}
        if set(mode0["required_observations"]) != expected_required:
            raise ValueError("Unsupported native encoder mode-0 filter")
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(intra_op_threads)
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(str(self.encoder_path), sess_options=options,
                                           providers=["CPUExecutionProvider"])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if (len(inputs) != 1 or inputs[0].name != "obs_dict" or inputs[0].shape != [1, 1762]
                or inputs[0].type != "tensor(float)" or len(outputs) != 1
                or outputs[0].name != "encoded_tokens" or outputs[0].shape != [1, 64]):
            raise ValueError("Expected SONIC obs_dict float32[1,1762] -> encoded_tokens[1,64]")
        self.quantize_dds = bool(quantize_dds)
        self.align_heading = bool(align_heading)
        self.apply_delta_heading = None
        self.offsets = {}
        offset = 0
        for name, dimension in ENCODER_FIELDS:
            self.offsets[name] = slice(offset, offset+dimension)
            offset += dimension
        assert offset == 1762
        self.provenance = {
            "backend": "onnxruntime_in_process_cpu", "onnxruntime_version": ort.__version__,
            "encoder_sha256": _sha(self.encoder_path), "observation_config_sha256": _sha(config_path),
            "mode_id": 0, "mode_scalar_not_one_hot": True,
            "obs_shape": [1, 1762], "output_shape": [1, 64],
            "fields": [list(field) for field in ENCODER_FIELDS],
            "mode_required_fields": sorted(expected_required),
            "future_frame_offsets_50hz": list(range(0, 50, 5)),
            "joint_reference": "absolute_IsaacLab_order_without_default_subtraction",
            "anchor_reference": "inverse_current_full_root_quaternion * heading_alignment * reference_root_quaternion",
            "rotation6d": "first_two_matrix_columns_flattened_rowwise",
            "align_heading": self.align_heading,
            "native_reference_source_sha256": SOURCE_SHA256.copy(),
        }

    def _base_quat(self, q):
        result = _array(q, 4, "current_base_quat_wxyz")
        if np.linalg.norm(result) < 1e-12:
            raise ValueError("Current root quaternion cannot be zero")
        return result.astype(np.float32).astype(np.float64) if self.quantize_dds else result

    def reset_heading(self, current_base_quat_wxyz, reference_quat_wxyz, *, delta_heading_rad=0.):
        """Native heading reset at the chosen reference/robot start frame."""
        base = self._base_quat(current_base_quat_wxyz)
        ref = _array(reference_quat_wxyz, 4, "reference_quat_wxyz")
        if np.linalg.norm(ref) < 1e-12:
            raise ValueError("Reference root quaternion cannot be zero")
        apply = _quat_mul(_native_heading(base), _quat_conjugate(_native_heading(ref)))
        delta = np.array([np.cos(delta_heading_rad/2), 0., 0., np.sin(delta_heading_rad/2)])
        self.apply_delta_heading = _quat_mul(delta, apply)
        self.provenance["heading_reset"] = {
            "robot_base_quat_wxyz": base.tolist(), "reference_quat_wxyz": ref.tolist(),
            "delta_heading_rad": float(delta_heading_rad),
            "apply_delta_heading_wxyz": self.apply_delta_heading.tolist(),
        }

    def gather_g1_observation(self, q29_future, dq29_future, reference_quat_wxyz,
                             current_base_quat_wxyz, *, joint_order="mujoco", playing=True):
        q = np.asarray(q29_future, dtype=np.float64)
        dq = np.asarray(dq29_future, dtype=np.float64)
        ref = np.asarray(reference_quat_wxyz, dtype=np.float64)
        if (q.shape != (10, 29) or dq.shape != (10, 29) or ref.shape != (10, 4)
                or not all(np.isfinite(v).all() for v in (q, dq, ref))
                or np.any(np.linalg.norm(ref, axis=1) < 1e-12)):
            raise ValueError("Expected finite q/dq[10,29] and nonzero reference quaternions[10,4]")
        if joint_order == "mujoco" or joint_order == "hardware":
            q = q[:, MUJOCO_TO_ISAACLAB]
            dq = dq[:, MUJOCO_TO_ISAACLAB]
        elif joint_order != "isaaclab":
            raise ValueError("joint_order must be mujoco, hardware, or isaaclab")
        base = self._base_quat(current_base_quat_wxyz)
        if self.apply_delta_heading is None:
            self.reset_heading(base, ref[0])
        if not playing:
            q = np.repeat(q[:1], 10, axis=0)
            dq = np.zeros_like(dq)
            ref = np.repeat(ref[:1], 10, axis=0)
        alignment = self.apply_delta_heading if self.align_heading else np.array([1., 0., 0., 0.])
        anchor = np.array([_rotation6d(_quat_mul(_quat_conjugate(base), _quat_mul(alignment, quat)))
                           for quat in ref])
        obs = np.zeros(1762, dtype=np.float64)
        # Scalar zero mode + 3 explicit zeros is already in the buffer.
        obs[self.offsets["motion_joint_positions_10frame_step5"]] = q.ravel()
        obs[self.offsets["motion_joint_velocities_10frame_step5"]] = dq.ravel()
        obs[self.offsets["motion_anchor_orientation_10frame_step5"]] = anchor.ravel()
        return obs.astype(np.float32)

    def infer_observation(self, observation1762):
        obs = np.asarray(observation1762, dtype=np.float32)
        if obs.shape != (1762,) or not np.isfinite(obs).all():
            raise ValueError("observation1762 must be finite shape (1762,)")
        return _array(self.session.run(["encoded_tokens"], {"obs_dict": obs[None]})[0][0], 64, "encoded_tokens")

    def encode_g1(self, q29_future, dq29_future, reference_quat_wxyz,
                  current_base_quat_wxyz, *, joint_order="mujoco", playing=True):
        """Return ``(token64, diagnostic)`` for native mode-0 future motion."""
        obs = self.gather_g1_observation(q29_future, dq29_future, reference_quat_wxyz,
                                         current_base_quat_wxyz, joint_order=joint_order, playing=playing)
        started = time.perf_counter()
        token = self.infer_observation(obs)
        return token, {"obs1762": obs, "encoded_tokens64": token.copy(),
                       "mode_id": 0, "playing": bool(playing),
                       "inference_wall_seconds": time.perf_counter()-started}

    def clone(self):
        result = copy.copy(self)
        result.provenance = copy.deepcopy(self.provenance)
        result.apply_delta_heading = (None if self.apply_delta_heading is None
                                      else self.apply_delta_heading.copy())
        return result

    def close(self):
        self.session = None
