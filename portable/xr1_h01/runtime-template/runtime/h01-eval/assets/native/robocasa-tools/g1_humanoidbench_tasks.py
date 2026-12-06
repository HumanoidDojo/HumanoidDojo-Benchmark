"""Local task pose preferences shared by physics, render mirrors and reset."""
import copy
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


def scale_vector(value):
    scale = np.broadcast_to(np.asarray(value, dtype=float), (3,)).copy()
    if not np.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError(f'Invalid task object scale: {value}')
    return scale


def inertia_tensor(diagonal, quaternion):
    rotation = Rotation.from_quat(np.asarray(quaternion)[[1, 2, 3, 0]]).as_matrix()
    return rotation@np.diag(diagonal)@rotation.T


def scaled_inertia(tensor, scale):
    """Transform central second moments at constant density under XYZ scaling."""
    scale = np.asarray(scale, dtype=float)
    second_moment = .5*np.trace(tensor)*np.eye(3)-tensor
    second_moment = np.prod(scale)*scale[:, None]*second_moment*scale[None, :]
    return np.trace(second_moment)*np.eye(3)-second_moment


def spec(scene, task, *, factory_background_physics='task_selective'):
    from humanoidbench.tasks import spec as source_spec
    row = source_spec(scene, task)
    path = Path(__file__).parent/'configs/humanoidbench_task_overrides.json'
    override = json.loads(path.read_text()).get(scene, {}).get(task)
    if override:
        compatible = row['source_sha256'] == override['source_sha256']
        row['local_override_status'] = {
            'status': 'applied' if compatible else 'skipped_source_changed',
            'override_source_sha256': override['source_sha256'],
            'current_source_sha256': row['source_sha256'],
        }
        # These edits belong to one Blender revision. A rebuilt environment
        # supplies its own poses, sizes and layout; never replay stale edits
        # into it or require updating their hash just to launch the new scene.
        if not compatible:
            override = None
    if override:
        row['reset'] = {**copy.deepcopy(row['reset']), **copy.deepcopy(override['reset'])}
        row['local_pose_override'] = override['description']
        if override.get('object_scales'):
            row['object_scales'] = copy.deepcopy(override['object_scales'])
        if override.get('object_friction'):
            row['object_friction'] = copy.deepcopy(override['object_friction'])
        if override.get('hand_servo'):
            row['hand_servo'] = copy.deepcopy(override['hand_servo'])
        if override.get('grasp_assist'):
            row['grasp_assist'] = copy.deepcopy(override['grasp_assist'])
        if override.get('support_geoms'):
            row['support_geoms'] = copy.deepcopy(override['support_geoms'])
        if override.get('disabled_free_bodies'):
            row['disabled_free_bodies'] = list(override['disabled_free_bodies'])
    from g1_humanoidbench_factory_cart import configure_task
    configure_task(scene, row)
    if scene != 'factory' or factory_background_physics == 'task_selective':
        from g1_humanoidbench_regions import region_profile
        region_profile(scene, row)
        return row
    if scene == 'factory':
        if factory_background_physics not in ('task_selective', 'fixed', 'full'):
            raise ValueError('Factory physics must be task_selective, fixed or full')
        frozen = []
        if factory_background_physics == 'fixed':
            from humanoidbench.env import ROOT
            model = ET.parse(ROOT/'scenes/factory/scene_g1.xml').getroot()
            for body in model.findall('.//body'):
                name = body.get('name', '')
                joint = body.find('joint')
                if (name.startswith('F30_') and name not in row['objects']
                        and joint is not None and joint.get('type') == 'free'):
                    frozen.append(name)
        if frozen:
            row['fixed_free_bodies'] = frozen
        row['physics_profile'] = {'factory_background_physics': factory_background_physics,
                                  'fixed_background_count': len(frozen),
                                  'scope': 'F30 background rack inventory only; visuals and collisions retained'}
    return row


def configure(env, *, factory_background_physics='task_selective'):
    if env.task:
        env.task = spec(env.scene, env.task['id'], factory_background_physics=factory_background_physics)
        env.reset()


def apply_model_overrides(root, task):
    """Apply task prop sizing and remove selected non-task movable clutter.

    Runs before compilation so mesh centering, bounds and ray acceleration
    structures are rebuilt by MuJoCo. Shared source meshes stay unchanged.
    """
    scales = (task or {}).get('object_scales', {})
    from g1_humanoidbench_grasp_assist import add_constraints
    add_constraints(root, task)
    for name, values in (task or {}).get('object_friction', {}).items():
        friction = np.asarray(values, dtype=float)
        if friction.shape != (3,) or not np.isfinite(friction).all() or (friction < 0).any():
            raise ValueError(f'Invalid task contact friction for {name}: {values}')
        body = root.find(f'.//body[@name="{name}"]')
        if body is None:
            raise ValueError(f'Missing friction override body: {name}')
        for geom in body.iter('geom'):
            if geom.get('contype', '1') == '0' and geom.get('conaffinity', '1') == '0':
                continue
            geom.set('friction', ' '.join(map(str, friction)))
            # SonicAdapter sets hand contact priority to 2. Match it so
            # pairwise friction mixing retains the cup's higher coefficients.
            geom.set('priority', str(max(2, int(geom.get('priority', '0')))))
    asset = root.find('asset')
    fixed = (task or {}).get('fixed_free_bodies', [])
    if set(fixed) & set((task or {}).get('disabled_free_bodies', [])):
        raise ValueError('A task body cannot be both fixed and removed')
    for name in fixed:
        if name in task.get('objects', []) or name.startswith('g1_'):
            raise ValueError(f'Cannot fix a required task object or robot: {name}')
        body = root.find(f'.//body[@name="{name}"]')
        joints = [] if body is None else body.findall('joint')+body.findall('freejoint')
        if (body is None or body.find('body') is not None or len(joints) != 1
                or (joints[0].tag != 'freejoint' and joints[0].get('type') != 'free')):
            raise ValueError(f'Background fixing expects a single free body: {name}')
        body.remove(joints[0])
    for name in (task or {}).get('visual_only_bodies', []):
        if name in task.get('objects', []) or name.startswith('g1_'):
            raise ValueError(f'Cannot deactivate required task object: {name}')
        body = root.find(f'.//body[@name="{name}"]')
        if body is None:
            raise ValueError(f'Missing background prop: {name}')
        for node in body.iter('body'):
            for joint in list(node.findall('joint')) + list(node.findall('freejoint')):
                value = task.get('visual_only_joint_poses', {}).get(joint.get('name'))
                if value is not None:
                    if joint.get('type', 'hinge') != 'hinge':
                        raise ValueError('Static authored joint pose requires a hinge')
                    axis = np.fromstring(joint.get('axis', '0 0 1'), sep=' ')
                    rotation = Rotation.from_rotvec(axis/np.linalg.norm(axis)*value)
                    pivot = np.fromstring(joint.get('pos', '0 0 0'), sep=' ')
                    q = np.fromstring(node.get('quat', '1 0 0 0'), sep=' ')
                    original = Rotation.from_quat(q[[1, 2, 3, 0]])
                    pos = np.fromstring(node.get('pos', '0 0 0'), sep=' ')
                    node.set('pos', ' '.join(map(str, pos+original.apply(pivot-rotation.apply(pivot)))))
                    node.set('quat', ' '.join(map(str, (original*rotation).as_quat()[[3, 0, 1, 2]])))
                node.remove(joint)
            for geom in node.findall('geom'):
                geom.set('contype', '0')
                geom.set('conaffinity', '0')
    # Remove only constraints whose joints were made visual-only.
    existing_joints = {j.get('name') for b in root.findall('.//body') for j in b.findall('joint')+b.findall('freejoint')}
    equality = root.find('equality')
    if equality is not None:
        for constraint in list(equality):
            if constraint.tag == 'joint' and any(constraint.get(k) and constraint.get(k) not in existing_joints for k in ('joint1','joint2')):
                equality.remove(constraint)
    unused_meshes = set()
    for name in (task or {}).get('disabled_free_bodies', []):
        if name in task.get('objects', []) or name.startswith('g1_'):
            raise ValueError(f'Cannot remove a required task object or robot: {name}')
        body = root.find(f'.//body[@name="{name}"]')
        if body is None or body.find('body') is not None:
            raise ValueError(f'Decluttering expects a single free body: {name}')
        joints = body.findall('joint')+body.findall('freejoint')
        if len(joints) != 1 or (joints[0].tag != 'freejoint' and joints[0].get('type') != 'free'):
            raise ValueError(f'Decluttering expects one free joint: {name}')
        body.remove(joints[0])
        for geom in list(body.findall('geom')):
            if geom.get('mesh'):
                unused_meshes.add(geom.get('mesh'))
            body.remove(geom)
        # Keep an empty fixed body for stable source-to-USD body IDs. It has
        # no DOFs, contact shapes or visible surfaces and cannot move or fall.
    referenced_meshes = {g.get('mesh') for g in root.iter('geom') if g.get('mesh')}
    for mesh in list(asset.findall('mesh')):
        if mesh.get('name') in unused_meshes-referenced_meshes:
            asset.remove(mesh)
    for name, value in scales.items():
        scale = scale_vector(value)
        uniform = np.all(scale == scale[0])
        body = root.find(f'.//body[@name="{name}"]')
        if body is None or body.find('body') is not None:
            raise ValueError(f'Task scaling expects a single rigid body: {name}')

        def multiply(element, field, factor):
            if field in element.attrib:
                values = np.fromstring(element.get(field), sep=' ')*factor
                element.set(field, ' '.join(format(float(v), '.17g') for v in values))

        meshes = {}
        for geom in body.findall('geom'):
            multiply(geom, 'pos', scale)
            if geom.get('type') == 'mesh':
                original = geom.get('mesh')
                if original not in meshes:
                    mesh = copy.deepcopy(asset.find(f'mesh[@name="{original}"]'))
                    mesh.set('name', 'hb_scaled_'+name+'_'+original)
                    if 'scale' not in mesh.attrib:
                        mesh.set('scale', '1 1 1')
                    multiply(mesh, 'scale', scale)
                    asset.append(mesh)
                    meshes[original] = mesh.get('name')
                geom.set('mesh', meshes[original])
            else:
                if uniform:
                    multiply(geom, 'size', scale[0])
                else:
                    q = np.fromstring(geom.get('quat', '1 0 0 0'), sep=' ')
                    r = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
                    local_scale = r.T@np.diag(scale)@r
                    if not np.allclose(local_scale, np.diag(np.diag(local_scale)), atol=1e-10):
                        raise ValueError(f'XYZ scaling would shear primitive {geom.get("name")}')
                    if geom.get('type') not in ('box', 'ellipsoid'):
                        raise ValueError(f'Unsupported primitive for XYZ scaling: {geom.get("type")}')
                    multiply(geom, 'size', np.diag(local_scale))
        for site in body.findall('site'):
            multiply(site, 'pos', scale)
            multiply(site, 'size', float(np.min(scale)))
        inertial = body.find('inertial')
        if inertial is None:
            raise ValueError(f'Task scaling requires explicit inertia: {name}')
        multiply(inertial, 'pos', scale)
        multiply(inertial, 'mass', float(np.prod(scale)))
        if uniform:
            multiply(inertial, 'diaginertia', scale[0]**5)
            multiply(inertial, 'fullinertia', scale[0]**5)
        else:
            if 'fullinertia' in inertial.attrib:
                xx, yy, zz, xy, xz, yz = np.fromstring(inertial.get('fullinertia'), sep=' ')
                tensor = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
            else:
                tensor = inertia_tensor(np.fromstring(inertial.get('diaginertia'), sep=' '),
                                        np.fromstring(inertial.get('quat', '1 0 0 0'), sep=' '))
            tensor = scaled_inertia(tensor, scale)
            inertial.attrib.pop('diaginertia', None)
            inertial.attrib.pop('quat', None)
            inertial.set('fullinertia', ' '.join(format(float(v), '.17g') for v in
                          (tensor[0, 0], tensor[1, 1], tensor[2, 2], tensor[0, 1], tensor[0, 2], tensor[1, 2])))
    # Thin sole surfaces approximate the compressed underside of the plush
    # feet. Coordinates are already in the scaled body frame; no mass is added.
    for name, geoms in (task or {}).get('support_geoms', {}).items():
        body = root.find(f'.//body[@name="{name}"]')
        if body is None:
            raise ValueError(f'Missing task body for contact supports: {name}')
        for geom in geoms:
            ET.SubElement(body, 'geom', name=geom['name'], type='box',
                          pos=' '.join(map(str, geom['pos'])), size=' '.join(map(str, geom['size'])),
                          mass='0', contype='1', conaffinity='1', group='2', rgba='0 0 0 0')
    from g1_humanoidbench_factory_cart import apply_mujoco
    apply_mujoco(root, task)
    return dict(scales)


def apply_usd_model_overrides(engine):
    """Scale the original visual offset before applying the live body pose."""
    from pxr import Gf, UsdGeom
    from g1_humanoidbench_factory_cart import apply_usd
    apply_usd(engine)
    disabled = set((engine.env.task or {}).get('disabled_free_bodies', []))
    previous = set(getattr(engine, 'task_disabled_free_bodies', []))
    for name in disabled | previous:
        prim = engine.stage.GetPrimAtPath('/World/Bodies/'+name)
        if not prim:
            raise ValueError(f'Missing render body for decluttering: {name}')
        UsdGeom.Imageable(prim).GetVisibilityAttr().Set('invisible' if name in disabled else 'inherited')
    engine.task_disabled_free_bodies = sorted(disabled)
    scales = (engine.env.task or {}).get('object_scales', {})
    if getattr(engine, 'task_object_scales', None) == scales:
        return
    if getattr(engine, 'task_object_scales', None):
        raise ValueError('Recreate the render mirror before changing object scales')
    engine.entries = [(body, op, offset*Gf.Matrix4d().SetScale(Gf.Vec3d(*map(float, scale_vector(
        scales.get(engine.env.model.body(body).name, 1.)))))) for body, op, offset in engine.entries]
    engine.task_object_scales = dict(scales)
    engine.sync()
