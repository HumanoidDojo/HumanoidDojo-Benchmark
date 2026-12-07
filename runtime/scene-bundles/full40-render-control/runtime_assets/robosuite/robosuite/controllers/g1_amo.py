"""AMO inference and joint torque control, adapted from OpenTeleVision/AMO.

Copyright 2025 Jialong Li, Xuxin Cheng, Tianshu Huang, Xiaolong Wang.
Apache-2.0; see assets/LICENSE.AMO and assets/upstream_play_amo.py.txt.
This module only operates on in-process MuJoCo state.
"""

from collections import deque
import io
from pathlib import Path
import zipfile

import mujoco
import numpy as np
import torch

ASSETS = Path(__file__).resolve().parent.parent / "models/assets/robots/g1_dex3"
JOINT_NAMES = [
    side + "_" + part + "_joint"
    for side in ("left", "right")
    for part in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
] + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"] + [
    side + "_" + part + "_joint"
    for side in ("left", "right")
    for part in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")
]
DEFAULT_Q = np.array(
    [-0.1, 0, 0, 0.3, -0.2, 0] * 2 + [0, 0, 0]
    + [0.5, 0, 0.2, 0.3, 0.5, 0, -0.2, 0.3], dtype=np.float64
)
KP = np.array([150, 150, 150, 300, 80, 20] * 2 + [400] * 3 + [80, 80, 40, 60] * 2)
KD = np.array([2, 2, 2, 4, 2, 1] * 2 + [15] * 3 + [2, 2, 1, 1] * 2)
TORQUE_LIMITS = np.array([88, 139, 88, 139, 50, 50] * 2 + [88, 50, 50] + [25] * 8)


def quat_to_euler(q):
    w, x, y, z = q
    return np.array([
        np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
        np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)),
        np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
    ])


def load_policy(path, device):
    # Upstream tracing embeds a CUDA device literal in a zeros allocation.
    # map_location moves parameters, but does not change that literal. Rewrite
    # the serialized code in memory for CPU use; keep the source file intact.
    if device == "cpu":
        buffer = io.BytesIO()
        with zipfile.ZipFile(path) as src, zipfile.ZipFile(buffer, "w") as dst:
            for entry in src.infolist():
                content = src.read(entry.filename)
                if entry.filename.endswith(".py"):
                    content = content.replace(b'"cuda:0"', b'"cpu"')
                dst.writestr(entry, content)
        buffer.seek(0)
        return torch.jit.load(buffer, map_location=device).eval()
    return torch.jit.load(str(path), map_location=device).eval()


class AMOController:
    """50 Hz policy, with PD torque updates at every physics step.

    Command order: forward velocity, left velocity, yaw rate, pelvis height,
    torso yaw, torso pitch, torso roll. Units are metres, seconds and radians.
    """

    dt = 0.02

    def __init__(self, model, data, prefix="", device="cpu"):
        self.model, self.data, self.prefix = model, data, prefix
        self.device = device
        torch.set_num_threads(1)
        self.policy = load_policy(ASSETS / "amo_jit.pt", device)
        self.adapter = load_policy(ASSETS / "adapter_jit.pt", device)
        stats = torch.load(ASSETS / "adapter_norm_stats.pt", map_location="cpu", weights_only=False)
        self.stats = {k: torch.as_tensor(v, device=device, dtype=torch.float32) for k, v in stats.items()}
        self.joint_ids = np.array([model.joint(prefix + n).id for n in JOINT_NAMES])
        self.qadr = model.jnt_qposadr[self.joint_ids]
        self.vadr = model.jnt_dofadr[self.joint_ids]
        self.actuator_ids = np.array([model.actuator(prefix + n).id for n in JOINT_NAMES])
        self.root = model.body(prefix + "pelvis").id
        self.free_id = model.joint(prefix + "pelvis").id
        assert model.jnt_type[self.free_id] == mujoco.mjtJoint.mjJNT_FREE
        self.free_qadr = model.jnt_qposadr[self.free_id]
        self.free_vadr = model.jnt_dofadr[self.free_id]
        wrist_names = [prefix + side + "_wrist_" + axis + "_joint"
                       for side in ("left", "right") for axis in ("roll", "pitch", "yaw")]
        self.wrist_joints = np.array([
            model.joint(name).id for name in wrist_names
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0
        ], dtype=int)
        self.wrist_actuators = np.array([
            model.actuator(model.joint(int(j)).name).id for j in self.wrist_joints
        ], dtype=int)
        self.reset()

    def reset(self):
        self.last_action = np.zeros(23)
        self.history = deque([np.zeros(93) for _ in range(10)], maxlen=10)
        self.extra_history = deque([np.zeros(93) for _ in range(25)], maxlen=25)
        self.phase = np.array([0.25, 0.25])
        self.command = np.array([0., 0., 0., 0.75, 0., 0., 0.])
        self.target_command = self.command.copy()
        self.arm_target = DEFAULT_Q[15:].copy()
        self.wrist_target = np.zeros(len(self.wrist_joints))
        self.target = DEFAULT_Q.copy()
        q = self.data.qpos[self.free_qadr + 3:self.free_qadr + 7]
        self.target_yaw = quat_to_euler(q)[2]
        self.standing = True
        self.next_policy_time = float(self.data.time)

    def set_command(self, vx=0., vy=0., yaw_rate=0., height=0.75,
                    torso_yaw=0., torso_pitch=0., torso_roll=0.):
        self.target_command = np.clip(
            [vx, vy, yaw_rate, height, torso_yaw, torso_pitch, torso_roll],
            [-0.4, -0.25, -0.6, 0.5, -0.3, -0.25, -0.2],
            [0.6, 0.25, 0.6, 0.8, 0.3, 0.25, 0.2],
        )

    @torch.inference_mode()
    def update_policy(self):
        rate = np.array([0.6, 0.6, 1.0, 0.1, 0.4, 0.4, 0.4]) * self.dt
        self.command += np.clip(self.target_command - self.command, -rate, rate)
        vx, vy, yaw_rate, height, torso_yaw, pitch, roll = self.command
        self.target_yaw += yaw_rate * self.dt
        q = self.data.qpos[self.qadr].copy()
        dq = self.data.qvel[self.vadr].copy()
        quat = self.data.qpos[self.free_qadr + 3:self.free_qadr + 7]
        rpy = quat_to_euler(quat)
        # Rotational free-joint velocity is expressed in the local body frame.
        omega = self.data.qvel[self.free_vadr + 3:self.free_vadr + 6]
        dyaw = (rpy[2] - self.target_yaw + np.pi) % (2 * np.pi) - np.pi
        standing = abs(vx) < 0.1 and abs(vy) < 0.1 and abs(yaw_rate) < 0.1
        if standing:
            dyaw = 0.
            self.target_yaw = rpy[2]
        adapter_input = torch.as_tensor(
            np.r_[height, torso_yaw, pitch, roll, q[15:]],
            dtype=torch.float32, device=self.device,
        ).unsqueeze(0)
        s = self.stats
        adapted = self.adapter((adapter_input - s["input_mean"]) / (s["input_std"] + 1e-8))
        adapted = (adapted * s["output_std"] + s["output_mean"]).cpu().numpy().ravel()
        proprio = np.r_[omega * 0.25, rpy[:2], np.sin(dyaw), np.cos(dyaw),
                        q - DEFAULT_Q, dq * 0.05, self.last_action,
                        np.sin(self.phase * 2 * np.pi), adapted]
        demo = np.r_[q[15:], vx, vy, 0., torso_yaw, pitch, roll, [height] * 3]
        obs = np.r_[proprio, demo, np.zeros(3), np.asarray(self.history).ravel()]
        self.history.append(proprio)
        self.extra_history.append(proprio)
        raw = self.policy(
            torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0),
            torch.as_tensor(np.asarray(self.extra_history).ravel(),
                            dtype=torch.float32, device=self.device).unsqueeze(0),
        ).cpu().numpy().ravel()
        raw = np.clip(raw, -40., 40.)
        if raw.shape != (15,) or not np.isfinite(raw).all():
            raise RuntimeError("Invalid AMO policy output")
        self.last_action = np.r_[raw, (q - DEFAULT_Q)[15:] / 0.25]
        self.target = DEFAULT_Q + np.r_[raw * 0.25, np.zeros(8)]
        self.target[15:] = self.arm_target
        self.phase = (self.phase + self.dt * 1.3) % 1.
        if standing and np.any(np.abs(self.phase - 0.25) < 0.05):
            self.phase[:] = 0.25
        if not standing and np.all(np.abs(self.phase - 0.25) < 0.05):
            self.phase[:] = [0.25, 0.75]
        self.standing = standing

    def apply_control(self):
        if self.data.time + 1e-8 >= self.next_policy_time:
            self.update_policy()
            self.next_policy_time = float(self.data.time) + self.dt
        torque = KP * (self.target - self.data.qpos[self.qadr]) - KD * self.data.qvel[self.vadr]
        self.data.ctrl[self.actuator_ids] = np.clip(torque, -TORQUE_LIMITS, TORQUE_LIMITS)
        if self.wrist_joints.size:
            q = self.data.qpos[self.model.jnt_qposadr[self.wrist_joints]]
            dq = self.data.qvel[self.model.jnt_dofadr[self.wrist_joints]]
            self.data.ctrl[self.wrist_actuators] = np.clip(20 * (self.wrist_target - q) - dq, -5, 5)

    def step(self):
        self.apply_control()
        mujoco.mj_step(self.model, self.data)

    def state(self):
        return {
            "time": float(self.data.time),
            "position": self.data.xpos[self.root].copy(),
            "rpy": quat_to_euler(self.data.qpos[self.free_qadr + 3:self.free_qadr + 7]),
            "command": self.command.copy(),
        }
