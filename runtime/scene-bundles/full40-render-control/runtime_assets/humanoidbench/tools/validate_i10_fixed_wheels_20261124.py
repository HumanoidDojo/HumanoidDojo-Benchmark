"""Check I10 task-only passive caster locks and unchanged I08 steering.

Uses the production overlay and real authored cart/floor. This is a mechanism
check, not a claim of robot execution or I10 task completion.
"""
import copy
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS = Path('/home/wbc/BenchMark/robocasa-tools')
OUT = ROOT / 'artifacts/i10_fixed_wheels_20261124'
BEFORE = OUT / 'before'
sys.path[:0] = [str(ROOT), str(TOOLS)]
from g1_humanoidbench_factory_cart import apply_mujoco, configure_task

SWIVELS = [f'F06_wheel_{index}_swivel_joint' for index in range(4)]
AXLES = [f'F06_wheel_{index}_joint' for index in range(4)]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metadata_audit():
    for relative in ('scenes/factory/scene.xml', 'scenes/factory/scene_g1.xml'):
        assert digest(ROOT / relative) == digest(BEFORE / relative)
    old = json.loads((BEFORE / 'isaac_assets/factory/authoring_manifest.json').read_text())
    new = json.loads((ROOT / 'isaac_assets/factory/authoring_manifest.json').read_text())
    old.pop('source_sha256')
    assert new.pop('source_sha256') == digest(ROOT / 'source/blender_master/factory.blend')
    assert old == new
    old = json.loads((BEFORE / 'scenes/factory/task40_authoring.json').read_text())
    new = json.loads((ROOT / 'scenes/factory/task40_authoring.json').read_text())
    old.pop('source_sha256')
    assert new.pop('source_sha256') == digest(ROOT / 'source/blender_master/factory.blend')
    goal = new['goals']['I10']['push']['F06']
    assert goal == {'position_xy': [2.4546263, 6.7], 'destination': 'F03',
                    'label': '货堆侧传送带旁直行卸货区'}
    old['goals']['I10'] = new['goals']['I10']
    assert old == new
    return {'both_MJCF_exports_byte_identical_to_original': True,
            'physics_manifest_unchanged_except_source_sha': True,
            'all_other_task_metadata_unchanged': True, 'I10_push_goal': goal}


def task_root(task_id):
    root = ET.parse(ROOT / 'scenes/factory/scene.xml').getroot()
    task = {'id': task_id}
    configure_task('factory', task)
    apply_mujoco(root, task)
    once = ET.tostring(root)
    apply_mujoco(root, task)
    assert once == ET.tostring(root), 'Overlay must be idempotent'
    return root, task


def overlay_audit():
    a, task08 = task_root('I08')
    b, task10 = task_root('I10')
    assert 'cart_steering_overrides' not in task08
    assert task10['cart_steering_overrides'] == {'F06': 'fixed_local_x_v1'}
    eq = b.find('equality')
    locks = [node for node in eq if node.get('name', '').startswith('hb_I10_F06_')]
    assert len(locks) == 4
    for node in locks:
        assert node.get('joint1') in SWIVELS and node.get('polycoef') == '0 0 0 0 0'
        eq.remove(node)
    if not len(eq):
        b.remove(eq)
    assert ET.tostring(a) == ET.tostring(b), 'Overlay differs beyond I10 locks'
    authored = ET.parse(ROOT / 'scenes/factory/scene.xml').getroot()
    for name in SWIVELS + AXLES:
        old = authored.find(f'.//joint[@name="{name}"]')
        new = a.find(f'.//joint[@name="{name}"]')
        assert ET.tostring(old) == ET.tostring(new), name
    return {'I08_swivels_and_axles_unchanged': True,
            'I10_only_adds_four_passive_joint_equalities': True,
            'all_body_and_joint_ids_preserved': True, 'idempotent': True}


def isolated_model(task_id):
    path = ROOT / 'scenes/factory/scene.xml'
    root, _ = task_root(task_id)
    compiler = root.find('compiler')
    for node in root.findall('asset/*'):
        if node.get('file'):
            folder = compiler.get('meshdir' if node.tag == 'mesh' else 'texturedir', '')
            node.set('file', str((path.parent / folder / node.get('file')).resolve()))
    compiler.attrib.pop('meshdir', None)
    compiler.attrib.pop('texturedir', None)
    world = root.find('worldbody')
    cart = copy.deepcopy(world.find('body[@name="F06"]'))
    architecture = world.find('body[@name="Architecture"]')
    floor = architecture.find('geom[@name="factory_c484"]')
    assert floor is not None
    floor_body = ET.Element('body', architecture.attrib)
    floor_body.append(copy.deepcopy(architecture.find('inertial')))
    floor_body.append(copy.deepcopy(floor))
    for node in list(world):
        if node.tag != 'light':
            world.remove(node)
    world.extend((floor_body, cart))
    for tag in ('actuator', 'sensor', 'keyframe', 'tendon'):
        node = root.find(tag)
        if node is not None:
            root.remove(node)
    eq = root.find('equality')
    if eq is not None:
        for node in list(eq):
            if node.get('joint1') not in SWIVELS:
                eq.remove(node)
    kept = {node.get('name') for node in world.iter('body')}
    for node in list(root.find('contact')):
        if not all(node.get(key) in kept for key in ('body1', 'body2')):
            root.find('contact').remove(node)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def torque_check(task_id):
    model, data = isolated_model(task_id)
    joints = [model.joint(name).id for name in SWIVELS]
    qadr, dadr = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    for _ in range(250):
        mujoco.mj_step(model, data)
    start = data.qpos[qadr].copy()
    data.qfrc_applied[dadr] = .05
    for _ in range(200):
        mujoco.mj_step(model, data)
    delta = data.qpos[qadr] - start
    if task_id == 'I10':
        assert np.max(np.abs(delta)) < .001, delta
    else:
        assert np.min(np.abs(delta)) > .01, delta
    assert np.isfinite(data.qpos).all() and not any(w.number for w in data.warning)
    return {'task': task_id, 'steering_torque_nm': .05, 'duration_s': .4,
            'steering_delta_rad': delta.tolist(), **{
                field: int(getattr(model, field))
                for field in ('nq', 'nv', 'njnt', 'nbody', 'ngeom', 'neq')}}


def push_check():
    model, data = isolated_model('I10')
    cart = model.body('F06').id
    assert model.njnt == 9 and model.nq == 15 and model.nv == 14
    assert model.jnt_type[model.body_jntadr[cart]] == mujoco.mjtJoint.mjJNT_FREE
    wheels = [model.joint(name).id for name in AXLES]
    swivel_qadr = model.jnt_qposadr[[model.joint(name).id for name in SWIVELS]]
    goal = json.loads((ROOT / 'scenes/factory/task40_authoring.json').read_text())['goals']['I10']['push']['F06']['position_xy']
    direction = np.asarray(goal) - data.xpos[cart, :2]
    direction /= np.linalg.norm(direction)
    rolling_direction = data.xmat[cart].reshape(3, 3)[:2, 0]
    assert abs(np.dot(direction, rolling_direction)) > 1 - 1e-6
    for _ in range(500):
        mujoco.mj_step(model, data)
    start = data.xpos[cart].copy()
    angles = data.qpos[model.jnt_qposadr[wheels]].copy()
    data.xfrc_applied[cart, :2] = 10 * direction
    for _ in range(500):
        mujoco.mj_step(model, data)
    delta = data.xpos[cart] - start
    roll = data.qpos[model.jnt_qposadr[wheels]] - angles
    along = float(np.dot(delta[:2], direction))
    across = float(np.dot(delta[:2], [-direction[1], direction[0]]))
    assert along > .1 and abs(across) < .02 and abs(delta[2]) < .02, delta
    assert np.min(np.abs(roll)) > .5, roll
    assert np.max(np.abs(data.qpos[swivel_qadr])) < .001
    assert np.isfinite(data.qpos).all() and not any(w.number for w in data.warning)
    return {'scope': 'isolated real F06, task overlay, original rear floor',
            'force_world_xy_n': (10 * direction).tolist(), 'duration_s': 1.,
            'displacement_world_m': delta.tolist(), 'forward_progress_m': along,
            'lateral_motion_m': across, 'rolling_joint_delta_rad': roll.tolist(),
            'steering_angles_rad': data.qpos[swivel_qadr].tolist(), 'warnings': {}}


def production_audit():
    from humanoidbench.env import SceneEnv
    from g1_humanoidbench_camera_mounts import attach_camera_mounts
    from g1_humanoidbench_tasks import configure
    rows = []
    for task_id in ('I08', 'I10'):
        env = SceneEnv('factory', robot=True, task=task_id)
        try:
            configure(env)
            attach_camera_mounts(env)
            model = env.model
            ids = {name: int(model.joint(name).id) for name in SWIVELS + AXLES}
            locks = [model.equality(i).name for i in range(model.neq)
                     if model.equality(i).name.startswith('hb_I10_F06_')]
            assert len(locks) == (4 if task_id == 'I10' else 0)
            model_id = id(model)
            attach_camera_mounts(env)
            assert id(env.model) == model_id
            env.reset()
            assert {name: int(env.model.joint(name).id) for name in ids} == ids
            rows.append({'task': task_id, 'steering_lock_count': len(locks),
                         'camera_recompile_and_reset_passed': True, 'joint_ids': ids})
        finally:
            env.close()
    return rows


def main():
    paths = [ROOT / 'source/blender_master/factory.blend',
             ROOT / 'scenes/factory/scene.xml', ROOT / 'scenes/factory/scene_g1.xml',
             ROOT / 'isaac_assets/factory/native.usdc', ROOT / 'isaac_assets/factory/dual_render.usdc']
    hashes = {str(path.relative_to(ROOT)): digest(path) for path in paths}
    report = {'scope': 'I10 task-only caster locks; I08 freely steerable',
              'goal_metadata': metadata_audit(),
              'overlay': overlay_audit(), 'torque': [torque_check(t) for t in ('I08', 'I10')],
              'push': push_check(), 'production': production_audit()}
    for key in ('nq', 'nv', 'njnt', 'nbody', 'ngeom'):
        assert report['torque'][0][key] == report['torque'][1][key]
    assert all(digest(path) == hashes[str(path.relative_to(ROOT))] for path in paths)
    report.update(all_passed=True, source_and_exports_unchanged=hashes)
    (OUT / 'validation.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
