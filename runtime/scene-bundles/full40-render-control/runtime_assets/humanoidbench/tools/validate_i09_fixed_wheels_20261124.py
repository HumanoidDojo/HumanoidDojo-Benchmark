"""Focused F05 fixed-direction wheel audit and isolated passive push check.

Uses the saved scene floor and cart without a robot or surrounding fixtures.
It verifies asset behavior, not completion of the I09 manipulation task.
"""
from pathlib import Path
import copy
import hashlib
import json
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/i09_fixed_wheels_20261124'
BEFORE = OUT / 'before'
TOL = 3e-6
SWIVELS = [f'F05_wheel_{i}_swivel' for i in range(4)]
WHEELS = [f'F05_wheel_{i}' for i in range(4)]
ALLOWED = {'F05', *SWIVELS, *WHEELS}
TURNED = {f'factory_c{i}' for i in (227, 228, 229, 231, 232, 233,
                                  235, 236, 237, 239, 240, 241)}


def close(a, b):
    if isinstance(a, dict):
        assert set(a) == set(b), (set(a), set(b))
        for k in a:
            close(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b), (len(a), len(b))
        for x, y in zip(a, b):
            close(x, y)
    elif isinstance(a, (int, float)):
        assert np.isclose(a, b, atol=TOL, rtol=0), (a, b)
    elif isinstance(a, str):
        try:
            av, bv = np.array(a.split(), float), np.array(b.split(), float)
        except ValueError:
            assert a == b, (a, b)
        else:
            assert av.shape == bv.shape and np.allclose(av, bv, atol=TOL, rtol=0), (a, b)
    else:
        assert a == b, (a, b)


def same_tree(a, b, skip=()):
    assert a.tag == b.tag
    close({k: v for k, v in a.attrib.items() if k not in skip},
          {k: v for k, v in b.attrib.items() if k not in skip})
    assert len(a) == len(b), (a.tag, a.get('name'), len(a), len(b))
    for x, y in zip(a, b):
        same_tree(x, y)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def own_body(node):
    out = copy.deepcopy(node)
    for child in list(out):
        if child.tag == 'body':
            out.remove(child)
    return out


def xml_audit(filename):
    old_path = BEFORE / 'scenes/factory' / filename
    new_path = ROOT / 'scenes/factory' / filename
    old, new = ET.parse(old_path).getroot(), ET.parse(new_path).getroot()
    a = {n.get('name'): n for n in old.iter('body')}
    b = {n.get('name'): n for n in new.iter('body')}
    assert list(a) == list(b), 'Body IDs or ordering changed'
    unaffected = []
    for name in a.keys() - ALLOWED:
        same_tree(own_body(a[name]), own_body(b[name]))
        unaffected.append(name)
    owned_meshes = {g.get('mesh') for name in ALLOWED for g in b[name].findall('geom')
                    if g.get('mesh')}
    old_assets, new_assets = list(old.find('asset')), list(new.find('asset'))
    assert len(old_assets) == len(new_assets)
    changed_meshes = []
    for x, y in zip(old_assets, new_assets):
        allowed = x.tag == 'mesh' and x.get('name') in owned_meshes
        same_tree(x, y, skip=('file',) if allowed else ())
        if x.get('file') != y.get('file'):
            assert allowed
            changed_meshes.append(x.get('name'))
            # Wheels and swivel forks retain the same body-local geometry;
            # tiny differences arise from Blender's float transform inverse.
            if x.get('name') != 'factory_mesh_34':
                old_lines = (ROOT / 'scenes/factory' / x.get('file')).resolve().read_text().splitlines()
                new_lines = (ROOT / 'scenes/factory' / y.get('file')).resolve().read_text().splitlines()
                assert len(old_lines) == len(new_lines)
                for before_line, after_line in zip(old_lines, new_lines):
                    old_parts, new_parts = before_line.split(), after_line.split()
                    assert old_parts[0] == new_parts[0]
                    if old_parts[0] in ('v', 'vt', 'vn'):
                        close(' '.join(old_parts[1:]), ' '.join(new_parts[1:]))
                    else:
                        assert before_line == after_line
    for tag in ('compiler', 'option', 'default', 'visual', 'contact', 'equality', 'actuator', 'sensor'):
        x, y = old.find(tag), new.find(tag)
        assert (x is None) == (y is None), tag
        if x is not None:
            same_tree(x, y)
    for name in SWIVELS:
        assert len(a[name].findall('joint')) == 1
        assert not b[name].findall('joint'), name
        old_inertial = copy.deepcopy(a[name].find('inertial'))
        old_inertial.set('quat', old_inertial.get('quat', '1 0 0 0'))
        same_tree(old_inertial, b[name].find('inertial'))
        same_tree(a[name].find('site'), b[name].find('site'))
        close(a[name].get('pos'), b[name].get('pos'))
    for name in WHEELS:
        same_tree(a[name], b[name])
        joint = b[name].find('joint')
        assert joint.get('type') == 'hinge' and joint.get('limited') == 'false'
        close(joint.get('axis'), '0 1 0')
    close(a['F05'].attrib, b['F05'].attrib)
    same_tree(a['F05'].find('inertial'), b['F05'].find('inertial'))
    old_geoms = {g.get('name'): g for g in a['F05'].findall('geom')}
    new_geoms = {g.get('name'): g for g in b['F05'].findall('geom')}
    assert old_geoms.keys() == new_geoms.keys()
    for name, geom in old_geoms.items():
        same_tree(geom, new_geoms[name], skip=('pos', 'quat') if name in TURNED else ())
    deck = new_geoms['factory_c222']
    top = float(np.fromstring(deck.get('pos'), sep=' ')[2] + np.fromstring(deck.get('size'), sep=' ')[2])
    assert abs(top - .58) < TOL
    return {'export': filename, 'unchanged_other_body_count': len(unaffected),
            'unrelated_asset_declarations_unchanged': True,
            'changed_F05_mesh_resources': changed_meshes, 'upper_deck_local_m': top}


def manifest_audit():
    old = json.loads((BEFORE / 'isaac_assets/factory/authoring_manifest.json').read_text())
    new = json.loads((ROOT / 'isaac_assets/factory/authoring_manifest.json').read_text())
    a, b = ({n['id']: n for n in m['bodies']} for m in (old, new))
    assert list(a) == list(b)
    for name in a.keys() - ALLOWED:
        close(a[name], b[name])
    for field in ('size', 'collision_meshes', 'contact_exclusions', 'joint_couplings'):
        close(old[field], new[field])
    old_mass = sum(float(a[n]['inertial']['mass']) for n in ALLOWED)
    new_mass = sum(float(b[n]['inertial']['mass']) for n in ALLOWED)
    assert abs(old_mass - new_mass) < 1e-12
    source = digest(ROOT / 'source/blender_master/factory.blend')
    assert new['source_sha256'] == source
    textures = list((BEFORE / 'isaac_assets/factory/textures').rglob('*'))
    texture_count = 0
    for path in textures:
        if path.is_file():
            current = ROOT / path.relative_to(BEFORE)
            assert current.is_file() and digest(path) == digest(current), path
            texture_count += 1
    return {'unchanged_other_body_count': len(a.keys() - ALLOWED),
            'cart_assembly_mass_before_kg': old_mass, 'cart_assembly_mass_after_kg': new_mass,
            'unchanged_texture_file_count': texture_count,
            'source_sha256': source}


def isolated_model():
    path = ROOT / 'scenes/factory/scene.xml'
    root = ET.parse(path).getroot()
    compiler = root.find('compiler')
    for node in root.findall('asset/*'):
        if node.get('file'):
            directory = compiler.get('meshdir' if node.tag == 'mesh' else 'texturedir', '')
            node.set('file', str((path.parent / directory / node.get('file')).resolve()))
    compiler.attrib.pop('meshdir', None)
    compiler.attrib.pop('texturedir', None)
    world = root.find('worldbody')
    cart = copy.deepcopy(world.find("body[@name='F05']"))
    architecture = world.find("body[@name='Architecture']")
    floor = copy.deepcopy(architecture.find("geom[@name='factory_c483']"))
    assert floor is not None
    architecture_copy = ET.Element('body', architecture.attrib)
    architecture_copy.append(copy.deepcopy(architecture.find('inertial')))
    architecture_copy.append(floor)
    for node in list(world):
        if node.tag != 'light':
            world.remove(node)
    world.extend((architecture_copy, cart))
    for tag in ('equality', 'actuator', 'sensor', 'keyframe', 'tendon'):
        node = root.find(tag)
        if node is not None:
            root.remove(node)
    kept = {n.get('name') for n in world.iter('body')}
    contact = root.find('contact')
    for node in list(contact):
        if not all(node.get(k) in kept for k in ('body1', 'body2')):
            contact.remove(node)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def native_audit(model, data, direction):
    stage = Usd.Stage.Open(str(ROOT / 'isaac_assets/factory/native.usdc'))
    cache = UsdGeom.XformCache()
    fixed = []
    axles = []
    for name in SWIVELS:
        path = '/World/Joints/' + name + '_fixed'
        joint = UsdPhysics.FixedJoint(stage.GetPrimAtPath(path))
        assert joint and joint.GetPrim().IsA(UsdPhysics.FixedJoint), path
        assert joint.GetBody0Rel().GetTargets() == ['/World/Bodies/F05']
        assert joint.GetBody1Rel().GetTargets() == ['/World/Bodies/' + name]
        assert not stage.GetPrimAtPath('/World/Joints/' + name + '_joint')
        fixed.append(path)
    for name in WHEELS:
        joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath('/World/Joints/' + name + '_joint'))
        assert joint and joint.GetAxisAttr().Get() == 'X'
        parent = stage.GetPrimAtPath(joint.GetBody0Rel().GetTargets()[0])
        local_axis = Gf.Rotation(joint.GetLocalRot0Attr().Get()).TransformDir(Gf.Vec3d(1, 0, 0))
        axis = np.asarray(cache.GetLocalToWorldTransform(parent).TransformDir(local_axis))
        axis /= np.linalg.norm(axis)
        jid = model.joint(name + '_joint').id
        assert abs(np.dot(axis, data.xaxis[jid])) > 1 - 1e-6, (name, axis, data.xaxis[jid])
        assert abs(np.dot(axis, np.r_[direction, 0])) < 3e-6
        axles.append({'joint': name + '_joint', 'world_axis': axis.tolist()})
    return {'fixed_steering_joints': fixed, 'free_rolling_joints': axles,
            'native_world_axes_match_mujoco': True}


def push_check(model, data, direction):
    cart = model.body('F05').id
    assert model.njnt == 5 and model.nq == 11 and model.nv == 10
    assert model.jnt_type[model.body_jntadr[cart]] == mujoco.mjtJoint.mjJNT_FREE
    wheels = [model.joint(n + '_joint').id for n in WHEELS]
    for name in SWIVELS:
        assert model.body(name).jntnum == 0
    for _ in range(round(1. / model.opt.timestep)):
        mujoco.mj_step(model, data)
    start = data.xpos[cart].copy()
    angles = data.qpos[model.jnt_qposadr[wheels]].copy()
    model_forward = data.xmat[model.body(SWIVELS[0]).id].reshape(3, 3)[:, 0]
    assert np.dot(model_forward[:2], direction) > 1 - 1e-6
    data.xfrc_applied[cart, :2] = 20 * direction
    for _ in range(round(1. / model.opt.timestep)):
        mujoco.mj_step(model, data)
    delta = data.xpos[cart] - start
    roll = data.qpos[model.jnt_qposadr[wheels]] - angles
    along = float(np.dot(delta[:2], direction))
    across = float(np.dot(delta[:2], [-direction[1], direction[0]]))
    assert along > .1, delta
    assert abs(across) < .02, delta
    assert np.min(np.abs(roll)) > .5, roll
    assert abs(delta[2]) < .02
    assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
    warnings = {str(i): int(w.number) for i, w in enumerate(data.warning) if w.number}
    assert not warnings, warnings
    return {'scope': 'isolated real F05 and original scene floor; no robot or task completion',
            'settle_duration_s': 1., 'push_duration_s': 1., 'force_n': (20 * direction).tolist(),
            'displacement_world_m': delta.tolist(), 'progress_toward_goal_m': along,
            'lateral_motion_m': across, 'rolling_joint_delta_rad': roll.tolist(),
            'steering_dof_count': 0, 'warnings': warnings}


def main():
    report = {'xml': [xml_audit(n) for n in ('scene.xml', 'scene_g1.xml')],
              'manifest': manifest_audit()}
    task = json.loads((ROOT / 'scenes/factory/task40_authoring.json').read_text())
    goal = np.array(task['goals']['I09']['push']['F05']['position_xy'])
    model, data = isolated_model()
    direction = goal - data.xpos[model.body('F05').id, :2]
    direction /= np.linalg.norm(direction)
    report['native'] = native_audit(model, data, direction)
    report['push'] = push_check(model, data, direction)
    report['randomization'] = {'cart_xy_axis_limit_m': .1, 'cart_yaw_deg': 0,
                               'max_lateral_goal_miss_m': float(.1 * np.abs(direction).sum()),
                               'goal_radius_m': .20}
    report['all_passed'] = True
    (OUT / 'validation.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
