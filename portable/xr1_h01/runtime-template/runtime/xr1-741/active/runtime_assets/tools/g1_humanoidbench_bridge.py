"""Name-based SONIC adapter and local, bounded render-state transport.

The scene MJCF/USD exports stay unchanged. Only this physics model instance
receives the installed SONIC motor dynamics and effort/position limits.
"""
import hashlib
import json
import socket
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

BODY_NAMES = [s+'_'+p+'_joint' for s in ('left', 'right') for p in
              ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll')]
BODY_NAMES += ['waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint']
BODY_NAMES += [s+'_'+p+'_joint' for s in ('left', 'right') for p in
               ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow',
                'wrist_roll', 'wrist_pitch', 'wrist_yaw')]
# Unitree DDS hand order, independent of MJCF actuator order.
HAND_NAMES = [f'{s}_hand_{p}_joint' for s in ('left', 'right') for p in
              ('thumb_0', 'thumb_1', 'thumb_2', 'index_0', 'index_1', 'middle_0', 'middle_1')]
DEFAULT_Q = np.array([-.312, 0, 0, .669, -.363, 0]*2+[0]*3
                     +[.2, .2, 0, .6, 0, 0, 0]+[.2, -.2, 0, .6, 0, 0, 0])


class ControlCadence:
    """Keep SONIC state/command exchange at 500 Hz across physics substeps."""
    def __init__(self, period=.002):
        self.period = period
        self.next_time = None

    def due(self, sim_time):
        if self.next_time is None:
            self.next_time = sim_time+self.period
            return True
        if sim_time < self.next_time-1e-10:
            return False
        self.next_time += max(1, int(np.floor((sim_time-self.next_time+1e-10)/self.period))+1)*self.period
        return True


def validate_exports(root, scene):
    root = Path(root)
    meta = json.loads((root/'isaac_assets'/scene/'dual_render.json').read_text())
    paths = [(root/'source/blender_master'/f'{scene}.blend', meta['source_sha256']),
             (root/'isaac_assets'/scene/'native.usdc', meta['native_sha256']),
             (root/'scenes'/scene/'scene_g1.xml', meta['mjcf_sha256']['scene_g1.xml'])]
    for path, expected in paths:
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Stale aligned asset: {path}; rebuild humanoidbench dual exports')
    if not (root/'isaac_assets'/scene/'dual_render.usdc').is_file():
        raise FileNotFoundError(f'Missing dual_render.usdc for {scene}')
    return meta


class SonicAdapter:
    def __init__(self, env, sonic_root):
        self.env, self.model, self.data = env, env.model, env.data
        self.transport = None
        from g1_factory_scoring_backend import module
        load_thresholds = module('g1_task_scoring', env.scene, (env.task or {}).get('id')).load_thresholds
        self.fall_thresholds = load_thresholds(task_id=(env.task or {}).get('id'))['values']
        m = self.model
        self.names = BODY_NAMES+HAND_NAMES
        self.joints = np.array([m.joint('g1_'+n).id for n in self.names])
        self.qa = m.jnt_qposadr[self.joints]
        self.va = m.jnt_dofadr[self.joints]
        self.acts = np.array([m.actuator('g1_'+n).id for n in self.names])
        if len(set(self.acts)) != 43 or m.nu != 43:
            raise ValueError('Expected one G1 with 29 body and 14 Dex3 motors')
        if not np.array_equal(m.actuator_trnid[self.acts, 0], self.joints):
            raise ValueError('Actuator/joint mapping mismatch')
        self.pelvis = m.body('g1_pelvis').id
        self.torso = m.body('g1_torso_link').id
        free = m.joint('g1_floating_base_joint').id
        self.rootqa, self.rootva = m.jnt_qposadr[free], m.jnt_dofadr[free]
        source = Path(sonic_root)/'gear_sonic_deploy/g1/g1_29dof_with_hand.xml'
        raw = source.read_bytes()
        xml = ET.fromstring(raw)
        joints = {j.get('name'): j for j in xml.findall('.//worldbody//joint')}
        motors = {a.get('joint'): a for a in xml.findall('./actuator/motor')}
        self.limits = np.array([np.fromstring(motors[n].attrib['ctrlrange'], sep=' ') for n in self.names])
        ranges = np.array([np.fromstring(joints[n].attrib['range'], sep=' ') for n in self.names])
        # The scene carries Dex3-1, while SONIC's training MJCF contains an
        # older hand revision. Keep the actual hand's physical joint limits.
        ranges[29:] = m.jnt_range[self.joints[29:]]
        if ranges.shape != (43, 2) or self.limits.shape != (43, 2):
            raise ValueError('Invalid installed SONIC limits')
        if not np.isfinite(np.r_[ranges.ravel(), self.limits.ravel()]).all():
            raise ValueError('Nonfinite SONIC limits')
        m.jnt_range[self.joints] = ranges
        m.jnt_limited[self.joints] = True
        m.jnt_actfrcrange[self.joints] = self.limits
        m.jnt_actfrclimited[self.joints] = True
        m.actuator_ctrlrange[self.acts] = self.limits
        m.actuator_forcerange[self.acts] = self.limits
        m.actuator_ctrllimited[self.acts] = True
        m.actuator_forcelimited[self.acts] = True
        # These MJCF actuators are raw motors, never convert scene mechanisms.
        if np.any(m.actuator_biastype[self.acts]) or not np.allclose(m.actuator_gainprm[self.acts, 0], 1):
            raise ValueError('SONIC requires direct torque motors')
        m.dof_damping[self.va[:29]] = .05
        m.dof_armature[self.va[:29]] = .01
        m.dof_frictionloss[self.va[:29]] = .2
        m.dof_frictionloss[self.va[[19, 20, 21, 26, 27, 28]]] = .1
        # Match the working RoboCasa Dex3-1 servo, whose tiny finger inertias
        # need rotor armature for stable explicit motor PD at a 2 ms step.
        m.dof_damping[self.va[29:]] = .1
        m.dof_armature[self.va[29:]] = .001
        m.dof_frictionloss[self.va[29:]] = .01
        servo = {'kp': 6., 'kd': .15, 'max_effort_nm': .6}
        servo.update((env.task or {}).get('hand_servo', {}))
        if set(servo) != {'kp', 'kd', 'max_effort_nm'} or any(
                not np.isfinite(value) or value <= 0 for value in servo.values()):
            raise ValueError('Invalid task hand servo parameters')
        self.hand_kp, self.hand_kd = float(servo['kp']), float(servo['kd'])
        self.hand_effort_limits = np.maximum(self.limits[29:, 0], -servo['max_effort_nm']), np.minimum(
            self.limits[29:, 1], servo['max_effort_nm'])
        for geom in range(m.ngeom):
            body = m.body(int(m.geom_bodyid[geom])).name
            mesh = m.mesh(int(m.geom_dataid[geom])).name if m.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH else ''
            if not m.geom_contype[geom] or not body.startswith('g1_'):
                continue
            if '_hand_' in body or '_hand_palm_' in mesh:
                m.geom_solref[geom, 0] = max(.004, 2*m.opt.timestep)
                m.geom_priority[geom] = 2
        from g1_humanoidbench_r10_cart import sync_hand_box_solver_parameters
        r10_contact = sync_hand_box_solver_parameters(m, env.task)
        from g1_humanoidbench_i10_box_contact import sync_solver_parameters as sync_i10_box_contact
        i10_contact = sync_i10_box_contact(m, env.task)
        self.provenance = {'model': str(source), 'sha256': hashlib.sha256(raw).hexdigest(),
                           'motor_order': self.names, 'effort_limits_nm': self.limits.tolist(),
                           'hand_joint_limits': 'scene Dex3-1',
                           'hand_dynamics': {'damping': .1, 'armature': .001, 'frictionloss': .01},
                           'hand_servo': dict(servo, effective_effort_limits_nm=np.column_stack(self.hand_effort_limits).tolist())}
        self.last_command = None
        self.hand_targets = np.zeros(14)
        from g1_humanoidbench_grasp_assist import GraspAssist
        self.grasp_assist = GraspAssist(env)
        self.provenance['grasp_assist'] = dict(self.grasp_assist.diagnostics(),
                                             config=self.grasp_assist.config)
        if r10_contact is not None:
            self.provenance['r10_hand_box_contact'] = r10_contact
        if i10_contact is not None:
            self.provenance['i10_box_contact'] = i10_contact

    def hand_diagnostics(self):
        return {
            'sim_time_s': float(self.data.time),
            'grasp_assist': self.grasp_assist.diagnostics(),
            'joint_names': HAND_NAMES,
            'measured_q': self.data.qpos[self.qa[29:]].tolist(),
            'measured_dq': self.data.qvel[self.va[29:]].tolist(),
            'servo_targets': self.hand_targets.tolist(),
            'motor_torque_nm': self.data.ctrl[self.acts[29:]].tolist(),
            'dds_target_q': (self.last_command[:215].reshape(43, 5)[29:, 0].tolist()
                             if self.last_command is not None else None),
            'dds_command_age_s': (self.last_command[216:218].tolist()
                                  if self.last_command is not None else None),
        }

    def body_diagnostics(self):
        motors = self.last_command[:145].reshape(29, 5) if self.last_command is not None else None
        return {
            'joint_names': BODY_NAMES,
            'measured_q': self.data.qpos[self.qa[:29]].tolist(),
            'measured_dq': self.data.qvel[self.va[:29]].tolist(),
            'target_q': motors[:, 0].tolist() if motors is not None else None,
            'target_dq': motors[:, 1].tolist() if motors is not None else None,
            'kp': motors[:, 2].tolist() if motors is not None else None,
            'kd': motors[:, 3].tolist() if motors is not None else None,
            'motor_torque_nm': self.data.ctrl[self.acts[:29]].tolist(),
            'dds_command_age_s': float(self.last_command[215]) if motors is not None else None,
        }

    def initialize(self, spawn=None):
        self.grasp_assist.reset()
        m, d = self.model, self.data
        d.qpos[self.qa[:29]] = DEFAULT_Q
        # Same startup thumb tuck and gentle hand PD as the RoboCasa launcher.
        self.hand_targets[:] = 0
        for side in range(2):
            ids = self.joints[29+7*side:36+7*side]
            bounds = m.jnt_range[ids]
            sign = 1 if side == 0 else -1
            closed = sign*np.array([0, .8, 1.2, -.9, -1.2, -.9, -1.2])
            target = closed*np.array([1, 1, 1, .5, .5, .5, .5])
            self.hand_targets[side*7:side*7+7] = np.clip(target, *bounds.T)
        d.qpos[self.qa[29:]] = self.hand_targets
        d.qvel[:] = 0
        d.ctrl[:] = 0
        if spawn is not None:
            x, y, yaw = spawn
            d.qpos[self.rootqa:self.rootqa+2] = [x, y]
            d.qpos[self.rootqa+3:self.rootqa+7] = [np.cos(yaw/2), 0, 0, np.sin(yaw/2)]
        mujoco.mj_forward(m, d)
        from humanoidbench.ground_support import align_g1_to_floor
        align_g1_to_floor(m, d, self.rootqa)
        proximity = getattr(self.env, 'proximity_collision', None)
        if proximity is not None:
            proximity.update()
            mujoco.mj_forward(m, d)

    def snapshot(self):
        m, d = self.model, self.data
        q, v = self.rootqa, self.rootva
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.torso, velocity, 1)
        parts = [np.array([d.time]), d.qpos[self.qa[:29]], d.qvel[self.va[:29]],
                 d.qacc[self.va[:29]], d.actuator_force[self.acts[:29]],
                 d.qpos[q:q+7], d.qvel[v:v+6], d.qacc[v:v+6],
                 d.xquat[self.torso], velocity[[3, 4, 5, 0, 1, 2]]]
        for k in range(2):
            sl = slice(29+7*k, 36+7*k)
            parts.extend([d.qpos[self.qa[sl]], d.qvel[self.va[sl]]])
        return np.concatenate(parts)

    def exchange(self):
        return self.transport.exchange(self.snapshot()) if self.transport else None

    def apply_command(self, command):
        command = np.asarray(command)
        if command.size not in (219, 225) or not np.isfinite(command).all():
            raise ValueError('Invalid SONIC command packet')
        if command[215] > .25:
            raise RuntimeError('SONIC body command timed out')
        self.last_command = command.copy()
        motors = command[:215].reshape(43, 5)
        m, d = self.model, self.data
        torque = motors[:29, 2]*(motors[:29, 0]-d.qpos[self.qa[:29]])
        torque += motors[:29, 3]*(motors[:29, 1]-d.qvel[self.va[:29]])+motors[:29, 4]
        d.ctrl[self.acts[:29]] = np.clip(torque, *self.limits[:29].T)
        for k in range(2):
            sl = slice(29+7*k, 36+7*k)
            hs = slice(k*7, k*7+7)
            if d.time >= 1. and command[216+k] <= .5:
                target = np.clip(motors[sl, 0], *m.jnt_range[self.joints[sl]].T)
                self.hand_targets[hs] += np.clip(target-self.hand_targets[hs], -1.5*m.opt.timestep, 1.5*m.opt.timestep)
            torque = self.hand_kp*(self.hand_targets[hs]-d.qpos[self.qa[sl]])-self.hand_kd*d.qvel[self.va[sl]]
            d.ctrl[self.acts[sl]] = np.clip(torque, self.hand_effort_limits[0][hs], self.hand_effort_limits[1][hs])
        self.grasp_assist.update(motors[29:, 0], command[216:218])

    def check(self):
        d = self.data
        if not all(np.isfinite(x).all() for x in (d.qpos, d.qvel, d.ctrl)):
            raise RuntimeError('Nonfinite MuJoCo state')
        if (d.xpos[self.pelvis, 2] < self.fall_thresholds['fall_pelvis_m']
                or d.xmat[self.pelvis].reshape(3, 3)[2, 2] < self.fall_thresholds['fall_up_cos']):
            raise RuntimeError('G1 lost balance; physics stopped')


def encode_state(env, epoch, status, sequence):
    metadata = {'epoch': epoch, 'status': status, 'sequence': sequence,
                'sim_time': float(env.data.time), 'source_unix_s': __import__('time').time()}
    proximity = getattr(env, 'proximity_collision', None)
    if proximity is not None:
        metadata['proximity_collision'] = proximity.diagnostics()
    meta = json.dumps(metadata, allow_nan=False).encode()
    values = np.r_[env.data.qpos, env.data.qvel, env.whiteboard.erased].astype('<f8')
    return struct.pack('!I', len(meta))+meta+values.tobytes()


def decode_state(raw, env):
    size, = struct.unpack('!I', raw[:4])
    if size > 4096:
        raise ValueError('Invalid render metadata size')
    meta = json.loads(raw[4:4+size])
    values = np.frombuffer(raw[4+size:], dtype='<f8')
    nq, nv = env.model.nq, env.model.nv
    if len(values) != nq+nv+len(env.whiteboard.erased) or not np.isfinite(values).all():
        raise ValueError('Render state dimensions/nonfinite values')
    env.data.qpos[:] = values[:nq]
    env.data.qvel[:] = values[nq:nq+nv]
    env.whiteboard.erased[:] = values[nq+nv:].astype(bool)
    env.data.time = float(meta['sim_time'])
    proximity = getattr(env, 'proximity_collision', None)
    if proximity is not None and 'proximity_collision' in meta:
        proximity.set_active(meta['proximity_collision']['active_collision_guards'])
    return meta


def send_latest(sock, payload):
    """Dropping render frames is allowed; dropping physics steps is not."""
    try:
        sock.send(payload, socket.MSG_DONTWAIT)
        return True
    except BlockingIOError:
        return False


def recv_latest(sock):
    latest = None
    while True:
        try:
            raw = sock.recv(1_000_000, socket.MSG_DONTWAIT)
        except BlockingIOError:
            return latest
        if not raw:
            raise EOFError('Render state peer closed')
        latest = raw
