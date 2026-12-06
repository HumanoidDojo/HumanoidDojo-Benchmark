"""Raise R06's folding basket grip 15 cm, without moving its basket.

The reviewed source handle consists of two vertical cylinders and one horizontal
cylinder. Source assets remain immutable: MuJoCo receives an inline copy of the
original triangles, and the USD session layer stretches/translates the matching
original parts. The hinge and original bar radii remain unchanged.
"""
import copy
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


PROFILE = 'r06-basket-handle-plus-15cm-20261123'
R10_PROFILE = 'r10-basket-handle-plus-10cm-20261123'
TASK_FIELD = 'basket_handle_structure_overrides'
BASKET = 'R07'
HANDLE = 'R07_folding_handle'
HEIGHT_ADDITION = .15
ORIGINAL_HEIGHT = .12
NEW_HEIGHT = ORIGINAL_HEIGHT + HEIGHT_ADDITION
ARM_SCALE = NEW_HEIGHT / ORIGINAL_HEIGHT
INLINE_MESH = 'hb_r06_handle_15cm_mesh'
USD_PARTS = ('Foldable_basket_arm', 'Foldable_basket_arm_001', 'Foldable_basket_top_grip')
PROFILE_HEIGHTS = {PROFILE: HEIGHT_ADDITION, R10_PROFILE: .10}
PROFILE_MESHES = {PROFILE: INLINE_MESH, R10_PROFILE: 'hb_r10_handle_10cm_mesh'}
TASK_PROFILES = {'R06': (['R07', 'R01'], PROFILE)}


def height_addition_for_structure(structure):
    if not structure:
        return 0.
    if set(structure) != {HANDLE} or structure[HANDLE] not in PROFILE_HEIGHTS:
        raise ValueError(f'Unsupported basket handle structure: {structure}')
    return PROFILE_HEIGHTS[structure[HANDLE]]


def configure_task(scene, task):
    if scene != 'retail' or task['id'] not in TASK_PROFILES:
        return
    # The module filename remains stable for recorded-source compatibility.
    objects, profile = TASK_PROFILES[task['id']]
    if task.get('objects') != objects:
        raise ValueError(f'{task["id"]} source basket/destination binding changed; review the handle extension')
    task[TASK_FIELD] = {HANDLE: profile}


def _enabled(task):
    overrides = (task or {}).get(TASK_FIELD, {})
    if not overrides:
        return False
    objects, profile = TASK_PROFILES.get(task.get('id'), (None, None))
    if task.get('objects') != objects or overrides != {HANDLE: profile}:
        raise ValueError(f'Unsupported basket handle structure for {task.get("id")}: {overrides}')
    return True


def _vector(node, key, expected, tolerance=1e-6):
    if node is None:
        raise ValueError(f'Missing R06 handle element for {key}')
    value = np.fromstring(node.get(key, ''), sep=' ')
    if value.shape != np.shape(expected) or not np.allclose(value, expected, rtol=0, atol=tolerance):
        raise ValueError(f'R06 handle source geometry changed: {node.get("name", node.tag)} {key}')
    return value


def _text(values):
    return ' '.join(format(float(v), '.17g') for v in np.ravel(values))


def _reviewed_cylinder(handle, position, size, axis):
    """Match authored cylinder geometry without depending on export numbers."""
    matches = []
    for geom in handle.findall('geom'):
        if (geom.get('type') != 'cylinder' or geom.get('group') != '2'
                or not (int(geom.get('contype', '1')) or int(geom.get('conaffinity', '1')))):
            continue
        pos = np.fromstring(geom.get('pos', ''), sep=' ')
        half = np.fromstring(geom.get('size', ''), sep=' ')
        quat = np.fromstring(geom.get('quat', '1 0 0 0'), sep=' ')
        if pos.shape != (3,) or half.shape != (2,) or quat.shape != (4,):
            continue
        from scipy.spatial.transform import Rotation
        if not np.isfinite(quat).all() or np.linalg.norm(quat) <= 0:
            continue
        cylinder_axis = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()[:, 2]
        if (np.allclose(pos, position, rtol=0, atol=1e-6)
                and np.allclose(half, size, rtol=0, atol=1e-6)
                and np.allclose(np.abs(cylinder_axis), axis, rtol=0, atol=1e-6)):
            matches.append(geom)
    if len(matches) != 1:
        raise ValueError(f'R06 handle requires exactly one reviewed cylinder at {position}; found {len(matches)}')
    return matches[0]


def source_geometry(root):
    """Resolve the reviewed three-cylinder handle and its single visual mesh."""
    handle = root.find(f'.//body[@name="{HANDLE}"]')
    if handle is None:
        raise ValueError('Missing R06 folding handle')
    arms = [_reviewed_cylinder(handle, [x, 0., .06], [.009, .06], [0., 0., 1.])
            for x in (-.267, .267)]
    bar = _reviewed_cylinder(handle, [0., 0., .12], [.011, .267], [1., 0., 0.])
    visuals = [g for g in handle.findall('geom') if g.get('type') == 'mesh'
               and g.get('contype') == '0' and g.get('conaffinity') == '0']
    if len(visuals) != 1:
        raise ValueError('R06 handle requires exactly one reviewed visual mesh')
    visual = visuals[0]
    return dict(arms=[g.get('name') for g in arms], bar=bar.get('name'),
                visual=visual.get('name'), mesh=visual.get('mesh'))


def _source_obj(root, mesh):
    from humanoidbench.env import ROOT
    path = Path(mesh.get('file', ''))
    if not path.is_absolute():
        compiler = root.find('compiler')
        directory = compiler.get('meshdir', '') if compiler is not None else ''
        path = ROOT / 'scenes/retail' / directory / path
    return path.resolve()


def _extended_triangles(path, height_addition=HEIGHT_ADDITION):
    """Keep the reviewed OBJ topology; do not scale the horizontal grip radius."""
    vertices, faces = [], []
    for line in path.read_text().splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == 'v':
            vertices.append([float(v) for v in fields[1:4]])
        elif fields[0] == 'f':
            if len(fields) != 4:
                raise ValueError('R06 handle visual must retain triangulated source faces')
            face = [int(value.split('/')[0]) for value in fields[1:]]
            faces.append([value-1 if value > 0 else len(vertices)+value for value in face])
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=int)
    # The original export deliberately splits each cylinder into its own block.
    # Validate every block's bounds before relying on this authored ordering.
    expected = (
        ([-.276, -.009, 0.], [-.258, .009, .12]),
        ([.258, -.009, 0.], [.276, .009, .12]),
        ([-.267, -.011, .109], [.267, .011, .131]),
    )
    if vertices.shape != (828, 3) or faces.shape != (276, 3):
        raise ValueError('R06 handle source mesh topology changed; review cylinder components')
    for index, (lo, hi) in enumerate(expected):
        part = vertices[index*276:(index+1)*276]
        if not (np.allclose(part.min(0), lo, rtol=0, atol=1e-6)
                and np.allclose(part.max(0), hi, rtol=0, atol=1e-6)):
            raise ValueError('R06 handle source mesh cylinder bounds changed')
        component_faces = faces[index*92:(index+1)*92]
        if np.any(component_faces < index*276) or np.any(component_faces >= (index+1)*276):
            raise ValueError('R06 handle source mesh component topology changed')
    vertices[:552, 2] *= (ORIGINAL_HEIGHT + height_addition) / ORIGINAL_HEIGHT
    vertices[552:, 2] += height_addition
    return vertices, faces


def inertia_parameters(extended=True, *, height_addition=HEIGHT_ADDITION):
    """Return reviewed body mass/COM/principal inertia for camera compile checks."""
    if not extended:
        return {'body_mass': .06,
                'body_ipos': np.array([-2.9802322e-08, 0., .065499991]),
                'body_inertia': np.array([8.8224977e-05, .0016093246, .0015259396]),
                'body_iquat': np.array([1., 0., 0., 0.])}
    new_height = ORIGINAL_HEIGHT + height_addition
    radius, bar_radius, half_width = .009, .011, .267
    old_volume = 2*np.pi*radius**2*ORIGINAL_HEIGHT + np.pi*bar_radius**2*(2*half_width)
    density = .06/old_volume
    arm_mass = density*np.pi*radius**2*new_height
    bar_mass = density*np.pi*bar_radius**2*(2*half_width)
    masses = np.array([arm_mass, arm_mass, bar_mass])
    positions = np.array([[-half_width, 0., new_height/2],
                          [half_width, 0., new_height/2], [0., 0., new_height]])
    com = np.average(positions, weights=masses, axis=0)
    arm_transverse = arm_mass*(3*radius**2+new_height**2)/12
    arm_axial = arm_mass*radius**2/2
    bar_axial = bar_mass*bar_radius**2/2
    bar_transverse = bar_mass*(3*bar_radius**2+(2*half_width)**2)/12
    intrinsic = [np.diag([arm_transverse, arm_transverse, arm_axial])]*2
    intrinsic += [np.diag([bar_axial, bar_transverse, bar_transverse])]
    tensor = np.zeros((3, 3))
    for mass, position, own in zip(masses, positions, intrinsic):
        delta = position-com
        tensor += own+mass*(np.dot(delta, delta)*np.eye(3)-np.outer(delta, delta))
    return {'body_mass': float(masses.sum()), 'body_ipos': com,
            'body_inertia': np.diag(tensor).copy(),
            'body_iquat': np.array([1., 0., 0., 0.])}


def _handle_inertia(body, height_addition=HEIGHT_ADDITION):
    inertial = body.find('inertial')
    if inertial is None or not np.isclose(float(inertial.get('mass', 0)), .06, rtol=0, atol=1e-8):
        raise ValueError('R06 handle source mass changed; review the inertia model')
    values = inertia_parameters(height_addition=height_addition)
    inertial.set('pos', _text(values['body_ipos']))
    inertial.set('mass', format(values['body_mass'], '.17g'))
    inertial.attrib.pop('quat', None)
    inertial.attrib.pop('fullinertia', None)
    inertial.set('diaginertia', _text(values['body_inertia']))


def apply_mujoco(root, task):
    if not _enabled(task):
        return
    height_addition = height_addition_for_structure(task[TASK_FIELD])
    inline_mesh = PROFILE_MESHES[task[TASK_FIELD][HANDLE]]
    handle = root.find(f'.//body[@name="{HANDLE}"]')
    basket = root.find(f'.//body[@name="{BASKET}"]')
    if handle is None or basket is None:
        raise ValueError('Missing R06 basket or folding handle')
    if any(g.get('mesh') == inline_mesh for g in handle.findall('geom')):
        return
    names = source_geometry(root)
    visual = handle.find(f'geom[@name="{names["visual"]}"]')
    _vector(handle, 'pos', [0., 0., .15])
    joint = handle.find('joint')
    if joint is None or joint.get('type') != 'hinge':
        raise ValueError('R06 handle requires its original folding hinge')
    _vector(joint, 'axis', [1., 0., 0.])
    _vector(joint, 'range', [-100., 0.])
    for name, x in zip(names['arms'], [-.267, .267]):
        geom = handle.find(f'geom[@name="{name}"]')
        if geom is None or geom.get('type') != 'cylinder':
            raise ValueError('Missing R06 handle arm collision cylinder')
        pos = _vector(geom, 'pos', [x, 0., .06])
        size = _vector(geom, 'size', [.009, .06])
        pos[2] += height_addition/2
        size[1] += height_addition/2
        geom.set('pos', _text(pos))
        geom.set('size', _text(size))
    bar = handle.find(f'geom[@name="{names["bar"]}"]')
    if bar is None or bar.get('type') != 'cylinder':
        raise ValueError('Missing R06 handle horizontal grip collision cylinder')
    pos = _vector(bar, 'pos', [0., 0., .12])
    _vector(bar, 'size', [.011, .267])
    pos[2] += height_addition
    bar.set('pos', _text(pos))
    for parent, name, expected in ((basket, 'R07_grasp', [0., 0., .27]),
                                   (handle, 'R07_folding_handle_grasp', [0., 0., .12])):
        site = parent.find(f'site[@name="{name}"]')
        pos = _vector(site, 'pos', expected)
        pos[2] += height_addition
        site.set('pos', _text(pos))
    mesh = root.find(f'asset/mesh[@name="{names["mesh"]}"]')
    if (visual is None or visual.get('mesh') != names['mesh']
            or mesh is None or not mesh.get('file')):
        raise ValueError('Missing original R06 folding handle visual mesh')
    vertices, faces = _extended_triangles(_source_obj(root, mesh), height_addition)
    inline = copy.deepcopy(mesh)
    inline.set('name', inline_mesh)
    inline.attrib.pop('file', None)
    inline.set('vertex', _text(vertices))
    inline.set('face', ' '.join(str(int(v)) for v in faces.ravel()))
    root.find('asset').append(inline)
    visual.set('mesh', inline_mesh)
    _handle_inertia(handle, height_addition)


def apply_usd(engine):
    if not _enabled(engine.env.task):
        return
    profile = engine.env.task[TASK_FIELD][HANDLE]
    height_addition = height_addition_for_structure(engine.env.task[TASK_FIELD])
    arm_scale = (ORIGINAL_HEIGHT + height_addition) / ORIGINAL_HEIGHT
    if getattr(engine, 'task_r08_handle_structure', None) == profile:
        return
    if getattr(engine, 'task_r08_handle_structure', None):
        raise ValueError('Recreate the render mirror before changing R06 handle structure')
    from pxr import Gf, Usd, UsdGeom
    stage = engine.stage
    parts = []
    for index, name in enumerate(USD_PARTS):
        prim = stage.GetPrimAtPath(f'/World/Bodies/{HANDLE}/{name}')
        if not prim:
            raise ValueError(f'Missing original R06 render handle component: {name}')
        operations = UsdGeom.Xformable(prim).GetOrderedXformOps()
        if len(operations) != 1 or operations[0].GetOpType() != UsdGeom.XformOp.TypeTransform:
            raise ValueError('R06 render handle component transform changed')
        original = Gf.Matrix4d(operations[0].Get())
        expected = ([-.267, 0., .06], [.267, 0., .06], [0., 0., .12])[index]
        if not np.allclose(original.ExtractTranslation(), expected, rtol=0, atol=1e-6):
            raise ValueError('R06 render handle component source pose changed')
        changed = (Gf.Matrix4d().SetScale(Gf.Vec3d(1., 1., arm_scale))*original
                   if index < 2 else original)
        translation = original.ExtractTranslation()
        translation[2] += height_addition/2 if index < 2 else height_addition
        changed.SetTranslateOnly(translation)
        parts.append((operations[0], changed))
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for operation, changed in parts:
            operation.Set(changed)
    engine.task_r08_handle_structure = profile
