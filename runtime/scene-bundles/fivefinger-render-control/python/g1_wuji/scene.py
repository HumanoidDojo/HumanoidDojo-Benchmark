"""Replace Dex3 descendants with official Wuji hands, retaining wrist cameras."""
import copy
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
from g1_inspire.inspire_scene import InspireAdapter

ASSETS = Path(__file__).resolve().parent / 'assets'
# SONIC/Dex3 wrist convention: fingers +X, palm normal left -Y/right +Y,
# index-finger side +Z. Wuji fingers +Z, flexion/palm normal +X on both hands;
# index side is -Y on the left and +Y on the right. Align all three axes.
MOUNT_QUAT_WXYZ = {'left': [.5, -.5, .5, -.5], 'right': [.5, .5, .5, .5]}


def joint_names(side):
    return [f'{side}_finger{f}_joint{j}' for f in range(1, 6) for j in range(1, 5)]


def attach_hands(env, output):
    base = output / 'scene_before_hands.xml'
    mujoco.mj_saveLastXML(str(base), env.model)
    root = ET.parse(base).getroot()
    wrist_source = ET.parse(Path(__file__).resolve().parents[1] /
        'g1_inspire/assets/model/g1_29dof_inspire_fixed.xml').getroot()
    removed = set()
    for side in ('left', 'right'):
        wrist = root.find(f'.//body[@name="g1_{side}_wrist_yaw_link"]')
        if wrist is None:
            raise ValueError(f'Missing G1 {side} wrist')
        # Remove Dex3 fused palm geometry/inertia and finger tree. Preserve the
        # existing wrist, named camera mounts, camera bodies, sensors and sites.
        for node in list(wrist):
            keep_geom = node.get('mesh') == f'g1_{side}_wrist_yaw_link'
            keep_mount = node.get('name', '').startswith('hb_d405_')
            if (node.tag == 'inertial' or node.tag == 'body' or
                    (node.tag == 'geom' and not keep_geom)) and not keep_mount:
                removed.update(n.get('name') for n in node.iter() if n.get('name'))
                wrist.remove(node)
        # Use the pre-existing non-Dex3 wrist inertia from the validated Inspire
        # assembly instead of retaining the fused Dex3 palm mass as well.
        wrist.append(copy.deepcopy(wrist_source.find(
            f'.//body[@name="{side}_wrist_yaw_link"]/inertial')))
        path = ASSETS / 'body/mjcf' / f'{side}.xml'
        source = ET.parse(path).getroot()
        meshdir = path.parent / source.find('compiler').get('meshdir')
        for mesh in source.findall('asset/mesh'):
            mesh = copy.deepcopy(mesh)
            mesh.set('file', str((meshdir / mesh.get('file')).resolve()))
            root.find('asset').append(mesh)
        hand = copy.deepcopy(source.find('worldbody/body'))
        # Rx(-90 left / +90 right) * Ry(90): align the palm plane as well
        # as the finger axis with the original SONIC/Dex3 wrist convention.
        hand.set('pos', '0.054 0 0')
        hand.set('quat', ' '.join(str(v) for v in MOUNT_QUAT_WXYZ[side]))
        for joint in hand.iter('joint'):
            joint.set('armature', joint.get('armature', '0.0002'))
            joint.set('damping', joint.get('damping', '0'))
        for geom in hand.iter('geom'):
            visual = geom.get('contype', '1') == '0' and geom.get('group') == '1'
            geom.set('group', '1' if visual else '2')
            geom.set('density', '0')  # All masses/inertias are explicit upstream.
        wrist.append(hand)
        for motor in source.findall('actuator/position'):
            root.find('actuator').append(copy.deepcopy(motor))
    for section in ('contact', 'sensor', 'actuator', 'equality', 'tendon'):
        parent = root.find(section)
        if parent is not None:
            for node in list(parent):
                if any(v in removed for n in node.iter() for v in n.attrib.values()):
                    parent.remove(node)
    # Serialized keyframes describe the old joint dimensions.
    for keyframe in root.findall('keyframe'):
        root.remove(keyframe)
    from g1_coffee_contacts import configure
    configure(root, task=(env.task or {}).get('id'))
    from g1_task_collision_profile import configure as configure_task_collisions
    env.task_collision_profile = configure_task_collisions(root, (env.task or {}).get('id'))
    if env.scene == 'tabletop_grill':
        from g1_contact_stability import configure as configure_stability
        configure_stability(root)
    root.set('model', 'G1_Wuji20_fullbody')
    model_path = output / 'scene_wuji.xml'
    ET.ElementTree(root).write(model_path, encoding='unicode')
    env.model = mujoco.MjModel.from_xml_path(str(model_path))
    env.data = mujoco.MjData(env.model)
    from humanoidbench.layout import snapshot_model
    from humanoidbench.magnetic_board import MagneticBoard
    from humanoidbench.whiteboard import Whiteboard
    env.magnet, env.whiteboard = MagneticBoard(env.model), Whiteboard(env.model)
    env._layout_base = snapshot_model(env.model)
    env.xml_path = model_path
    env.reset()
    if (env.task or {}).get('id')=='COFFEE':
        from g1_coffee_liquid_physics import install
        install(env)
    if env.model.nu != 69:
        raise ValueError(f'Expected 29+20+20 actuators, got {env.model.nu}')
    return model_path


class WujiAdapter(InspireAdapter):
    def __init__(self, env, sonic_root):
        names = joint_names('left') + joint_names('right')
        super().__init__(env, sonic_root, hand_joint_names=names, hand_model='Wuji Hand v1')
        source = json.loads((ASSETS / 'SOURCE.json').read_text())
        self.provenance.update(
            hand_source=source, hand_dof_per_side=20,
            hand_joint_names=names, hand_order=['left', 'right'],
            hand_mjcf_sha256={s: hashlib.sha256((ASSETS/'body/mjcf'/f'{s}.xml').read_bytes()).hexdigest()
                              for s in ('left', 'right')},
            hand_mount=dict(position=[.054, 0, 0], quaternion_wxyz=MOUNT_QUAT_WXYZ,
                            convention_version=2,
                            calibration='SONIC/Dex3 finger, palm-normal and index-side axes aligned; not hardware CAD validated'))

