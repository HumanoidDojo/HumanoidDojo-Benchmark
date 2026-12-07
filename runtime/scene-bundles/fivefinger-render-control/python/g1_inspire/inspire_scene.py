"""I01 floating-base G1, SONIC body motors and the validated Inspire hands."""
import copy
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from g1_humanoidbench_bridge import SonicAdapter, BODY_NAMES, DEFAULT_Q

ROOT = Path(__file__).resolve().parent
HANDS = ROOT / 'assets'


def attach_hands(env, output):
    """Graft wrists/hands into an already configured I01; preserve scene joints."""
    base = output / 'scene_before_hands.xml'
    mujoco.mj_saveLastXML(str(base), env.model)
    root = ET.parse(base).getroot()  # MuJoCo serializes in radians.
    assert root.find('compiler').get('angle') == 'radian'
    path = HANDS / 'model/g1_29dof_inspire_fixed.xml'
    source = ET.parse(path).getroot()
    removed_names = set()
    needed_meshes = set()
    for side in ('left', 'right'):
        dst = root.find(f'.//body[@name="g1_{side}_wrist_yaw_link"]')
        src = source.find(f'.//body[@name="{side}_wrist_yaw_link"]')
        for node in list(dst):
            if node.tag in ('body', 'inertial', 'geom') and not node.get('name', '').startswith('hb_d405_'):
                removed_names.update(n.get('name') for n in node.iter() if n.get('name'))
                dst.remove(node)
        for node in src:
            if node.tag not in ('body', 'inertial', 'geom'):
                continue
            cloned = copy.deepcopy(node)
            for geom in cloned.iter('geom'):
                if geom.get('mesh'):
                    needed_meshes.add(geom.get('mesh'))
                    geom.set('mesh', 'inspire_mesh_' + geom.get('mesh'))
                visual = geom.get('contype') == '0'
                geom.set('group', '1' if visual else '2')
                geom.set('friction', '1 .005 .0001')
                geom.set('condim', '3')
            dst.append(cloned)
    # Old hand contacts/sensors/motors must not refer to deleted bodies/joints.
    for section in ('contact', 'sensor', 'actuator', 'equality', 'tendon'):
        parent = root.find(section)
        if parent is not None:
            for node in list(parent):
                if any(value in removed_names for n in node.iter() for value in n.attrib.values()):
                    parent.remove(node)
    meshdir = source.find('compiler').get('meshdir', '')
    for mesh in source.findall('asset/mesh'):
        if mesh.get('name') in needed_meshes:
            mesh = copy.deepcopy(mesh)
            mesh.set('name', 'inspire_mesh_' + mesh.get('name'))
            mesh.set('file', str((path.parent / meshdir / mesh.get('file')).resolve()))
            root.find('asset').append(mesh)
    for node in source.findall('actuator/position'):
        node = copy.deepcopy(node)
        name = node.get('name')
        if name.endswith(('pinky_proximal', 'ring_proximal', 'middle_proximal', 'thumb_proximal_pitch')):
            node.set('kp', '5' if name.endswith('thumb_proximal_pitch') else '8')
            node.set('kv', '.12')
        root.find('actuator').append(node)
    equality = root.find('equality')
    if equality is None:
        equality = ET.SubElement(root, 'equality')
    for node in source.findall('equality/*'):
        equality.append(copy.deepcopy(node))
    contact = root.find('contact')
    if contact is None:
        contact = ET.SubElement(root, 'contact')
    # The source exclusions include the wrist name; body names retain G1 prefix.
    for node in source.findall('contact/exclude'):
        if any(node.get(k, '').startswith(('L_', 'R_')) for k in ('body1', 'body2')):
            node = copy.deepcopy(node)
            for k in ('body1', 'body2'):
                if not node.get(k).startswith(('L_', 'R_')):
                    node.set(k, 'g1_' + node.get(k))
            contact.append(node)
    root.set('model', 'I01_G1_Inspire_fullbody')
    model_path = output / 'scene_inspire.xml'
    ET.ElementTree(root).write(model_path, encoding='unicode')
    env.model = mujoco.MjModel.from_xml_path(str(model_path))
    env.data = mujoco.MjData(env.model)
    from humanoidbench.magnetic_board import MagneticBoard
    from humanoidbench.whiteboard import Whiteboard
    from humanoidbench.layout import snapshot_model
    env.magnet, env.whiteboard = MagneticBoard(env.model), Whiteboard(env.model)
    env._layout_base = snapshot_model(env.model)
    env.xml_path = model_path
    env.reset()
    assert env.model.nu == 41, env.model.nu
    return model_path


class InspireAdapter(SonicAdapter):
    """DDS has a fixed Dex3 wire layout; only its 29 body motors are used.

    The unused 14 hand observation fields are zero padding, never dataset
    measurements. Actual Inspire targets/state are 12 named position channels.
    """
    def __init__(self, env, sonic_root, *, hand_joint_names=None, hand_model='Inspire V4'):
        self.env, self.model, self.data = env, env.model, env.data
        self.transport = self.last_command = None
        m = self.model
        self.names = BODY_NAMES
        self.joints = np.array([m.joint('g1_' + n).id for n in BODY_NAMES])
        self.qa, self.va = m.jnt_qposadr[self.joints], m.jnt_dofadr[self.joints]
        self.acts = np.array([m.actuator('g1_' + n).id for n in BODY_NAMES])
        self.hand_ids = np.array([i for i in range(m.nu) if m.actuator(i).name.startswith(('R_', 'L_'))]
            if hand_joint_names is None else [m.actuator(n+'_actuator').id for n in hand_joint_names])
        self.hand_names = [m.actuator(i).name for i in self.hand_ids]
        self.hand_qa = m.jnt_qposadr[m.actuator_trnid[self.hand_ids, 0]]
        self.hand_neutral = np.clip(np.zeros(len(self.hand_ids)), *m.actuator_ctrlrange[self.hand_ids].T)
        self.hand_targets = self.hand_neutral.copy()
        prefixes = ('L_', 'R_') if hand_joint_names is None else ('left_', 'right_')
        self.hand_side_indices = {side: np.array([i for i, name in enumerate(self.hand_names)
            if name.startswith(prefix)]) for side, prefix in zip(('left', 'right'), prefixes)}
        self.pelvis, self.torso = m.body('g1_pelvis').id, m.body('g1_torso_link').id
        free = m.joint('g1_floating_base_joint').id
        self.rootqa, self.rootva = m.jnt_qposadr[free], m.jnt_dofadr[free]
        source = Path(sonic_root) / 'gear_sonic_deploy/g1/g1_29dof_with_hand.xml'
        raw = source.read_bytes()
        xml = ET.fromstring(raw)
        motors = {n.get('joint'): n for n in xml.findall('actuator/motor')}
        joints = {n.get('name'): n for n in xml.findall('.//worldbody//joint')}
        self.limits = np.array([np.fromstring(motors[n].get('ctrlrange'), sep=' ') for n in BODY_NAMES])
        m.jnt_range[self.joints] = [np.fromstring(joints[n].get('range'), sep=' ') for n in BODY_NAMES]
        m.jnt_limited[self.joints] = True
        m.jnt_actfrcrange[self.joints] = self.limits
        m.jnt_actfrclimited[self.joints] = True
        m.actuator_ctrlrange[self.acts] = self.limits
        m.actuator_forcerange[self.acts] = self.limits
        m.actuator_ctrllimited[self.acts] = m.actuator_forcelimited[self.acts] = True
        m.dof_damping[self.va] = .05
        m.dof_armature[self.va] = .01
        m.dof_frictionloss[self.va] = .2
        m.dof_frictionloss[self.va[[19, 20, 21, 26, 27, 28]]] = .1
        from g1_background_contacts import configure_background_contacts
        configure_background_contacts(env)
        self.provenance = dict(body_model=str(source), body_sha256=hashlib.sha256(raw).hexdigest(),
                               body_names=BODY_NAMES, hand_names=self.hand_names,
                               hand_model=hand_model, dds_hands='14 unused zero-padding fields')

    def initialize(self, spawn=None):
        m, d = self.model, self.data
        self.last_command = None
        d.qpos[self.qa] = DEFAULT_Q
        d.qvel[:] = 0
        d.ctrl[:] = 0
        self.hand_targets[:] = self.hand_neutral
        d.qpos[self.hand_qa] = self.hand_neutral
        d.ctrl[self.hand_ids] = self.hand_neutral
        if spawn is not None:
            x, y, yaw = spawn
            d.qpos[self.rootqa:self.rootqa+2] = [x, y]
            d.qpos[self.rootqa+3:self.rootqa+7] = [np.cos(yaw/2), 0, 0, np.sin(yaw/2)]
        mujoco.mj_forward(m, d)
        from humanoidbench.ground_support import align_g1_to_floor
        align_g1_to_floor(m, d, self.rootqa)

    def snapshot(self):
        m, d, q, v = self.model, self.data, self.rootqa, self.rootva
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.torso, velocity, 1)
        return np.concatenate(([d.time], d.qpos[self.qa], d.qvel[self.va],
                               d.qacc[self.va], d.actuator_force[self.acts],
                               d.qpos[q:q+7], d.qvel[v:v+6], d.qacc[v:v+6],
                               d.xquat[self.torso], velocity[[3, 4, 5, 0, 1, 2]], np.zeros(28)))

    def apply_command(self, command):
        command = np.asarray(command)
        if command.size not in (219, 225) or not np.isfinite(command).all():
            raise ValueError('Invalid SONIC command packet')
        if command[215] > .25:
            from g1_sonic_recovery import BodyCommandTimeout
            raise BodyCommandTimeout(command[215])
        self.last_command = command.copy()
        motors = command[:145].reshape(29, 5)
        d = self.data
        torque = motors[:, 2]*(motors[:, 0]-d.qpos[self.qa])
        torque += motors[:, 3]*(motors[:, 1]-d.qvel[self.va])+motors[:, 4]
        d.ctrl[self.acts] = np.clip(torque, *self.limits.T)
        d.ctrl[self.hand_ids] = self.hand_targets
