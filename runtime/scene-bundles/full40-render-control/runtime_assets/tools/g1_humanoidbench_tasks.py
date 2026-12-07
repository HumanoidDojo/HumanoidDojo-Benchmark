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
    from g1_humanoidbench_scene_overrides import configure_task as configure_scene
    configure_scene(scene, row)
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
        if 'layout_poses' in override:
            row['layout'].setdefault('poses', {}).update(copy.deepcopy(override['layout_poses']))
        if 'robot_spawn_xy' in override:
            row['robot_spawn'] = {**row['robot_spawn'], 'xy': list(override['robot_spawn_xy'])}
        row['local_pose_override'] = override['description']
        if 'stock_offsets_world_m' in override:
            row['stock_offsets_world_m'] = copy.deepcopy(override['stock_offsets_world_m'])
        if 'fixed_world_camera' in override:
            row['fixed_world_camera'] = copy.deepcopy(override['fixed_world_camera'])
        if override.get('horizontal_door_handle'):
            row['horizontal_door_handle'] = True
        if override.get('goals'):
            row['goals'] = {**copy.deepcopy(row.get('goals', {})),
                            **copy.deepcopy(override['goals'])}
        if 'scanner_ray_visual' in override:
            row['scanner_ray_visual'] = copy.deepcopy(override['scanner_ray_visual'])
        if override.get('object_scales'):
            row['object_scales'] = {**row.get('object_scales', {}),
                                    **copy.deepcopy(override['object_scales'])}
        if override.get('object_friction'):
            row['object_friction'] = copy.deepcopy(override['object_friction'])
        if override.get('object_surface_friction'):
            row['object_surface_friction'] = copy.deepcopy(override['object_surface_friction'])
        if override.get('contact_friction'):
            row['contact_friction'] = copy.deepcopy(override['contact_friction'])
        if override.get('joint_dynamics'):
            row['joint_dynamics'] = copy.deepcopy(override['joint_dynamics'])
        if override.get('collision_geom_overrides'):
            row['collision_geom_overrides'] = copy.deepcopy(override['collision_geom_overrides'])
        for field in ('visual_geom_translations', 'fixed_background_subtrees'):
            if override.get(field):
                row[field] = copy.deepcopy(override[field])
        if override.get('collision_profile_file'):
            from g1_humanoidbench_chair_collision import profile_spec
            row['collision_profile'] = profile_spec(override['collision_profile_file'])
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
    from g1_humanoidbench_r05_shelf import configure_task as configure_r05_shelf_task
    configure_r05_shelf_task(scene, row)
    from g1_humanoidbench_r06_shelf import configure_task as configure_r06_shelf_task
    configure_r06_shelf_task(scene, row)
    from g1_humanoidbench_r07_checkout import configure_task as configure_r07_checkout_task
    configure_r07_checkout_task(scene, row)
    from g1_humanoidbench_r08_handle import configure_task as configure_r08_handle_task
    configure_r08_handle_task(scene, row)
    from g1_humanoidbench_h07_washer import configure_task as configure_h07_washer_task
    configure_h07_washer_task(scene, row)
    from g1_humanoidbench_r10_cart import configure_task as configure_r10_cart_task
    configure_r10_cart_task(scene, row)
    from g1_humanoidbench_i10_box_contact import configure_task as configure_i10_box_contact
    configure_i10_box_contact(scene, row)
    from g1_humanoidbench_inventory import configure as configure_inventory, filter_regions
    configure_inventory(scene, row)
    from g1_humanoidbench_part_contacts import configure as configure_contacts, record_profile
    configure_contacts(scene, row)
    if scene != 'factory' or factory_background_physics == 'task_selective':
        from g1_humanoidbench_regions import region_profile
        region_profile(scene, row)
        filter_regions(row)
        record_profile(row)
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
        filter_regions(row)
        record_profile(row)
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
    from g1_humanoidbench_scene_overrides import apply_model_overrides as apply_scene
    apply_scene(root, task)
    from g1_humanoidbench_grasp_assist import add_constraints
    add_constraints(root, task)
    from g1_humanoidbench_chair_collision import apply_collision_profile
    apply_collision_profile(root, task)
    # Keep reviewed background assemblies at their recorded baseline, including
    # articulated children. Collision geometry and render body names are retained.
    for name, pose in (task or {}).get('fixed_background_subtrees', {}).items():
        body = root.find(f'worldbody/body[@name="{name}"]')
        if body is None:
            raise ValueError(f'Missing top-level background assembly: {name}')
        names = {node.get('name', '') for node in body.iter('body')}
        if names & set(task.get('objects', [])) or any(n.startswith('g1_') for n in names):
            raise ValueError(f'Cannot freeze task objects or robot: {name}')
        position = np.asarray(pose['position'], dtype=float)
        quaternion = np.asarray(pose['quaternion'], dtype=float)
        if (position.shape != (3,) or quaternion.shape != (4,)
                or not np.isfinite(position).all() or not np.isfinite(quaternion).all()
                or not np.isclose(np.linalg.norm(quaternion), 1., rtol=0, atol=1e-8)):
            raise ValueError(f'Invalid background baseline pose: {name}')
        body.set('pos', ' '.join(format(float(v), '.17g') for v in position))
        body.set('quat', ' '.join(format(float(v), '.17g') for v in quaternion))
        for node in body.iter('body'):
            for joint in list(node.findall('joint')) + list(node.findall('freejoint')):
                if joint.get('ref', '0') != '0':
                    raise ValueError(f'Background freeze requires zero joint reference: {name}')
                node.remove(joint)
    # Translations use the owning body's axes and are guarded by source revision.
    for name, change in (task or {}).get('visual_geom_translations', {}).items():
        geom = root.find(f'.//geom[@name="{name}"]')
        if (geom is None or geom.get('type') != 'mesh'
                or geom.get('contype', '1') != '0' or geom.get('conaffinity', '1') != '0'):
            raise ValueError(f'Visual translation requires a non-colliding mesh: {name}')
        delta = np.asarray(change['offset'], dtype=float)
        if delta.shape != (3,) or not np.isfinite(delta).all():
            raise ValueError(f'Invalid visual translation: {name}')
        position = np.fromstring(geom.get('pos', '0 0 0'), sep=' ') + delta
        geom.set('pos', ' '.join(format(float(v), '.17g') for v in position))
    # Fit passive collision proxies or tune one surface independently of the
    # rest of its body. Keep render meshes, explicit inertia and robot geoms.
    for name, fields in (task or {}).get('collision_geom_overrides', {}).items():
        geom = root.find(f'.//geom[@name="{name}"]')
        if (geom is None or geom.get('type') != 'box' or geom.get('group') != '2'
                or geom.get('contype', '1') == '0' or name.startswith('g1_')):
            raise ValueError(f'Collision override requires an existing passive box proxy: {name}')
        if not fields or set(fields) - {'pos', 'size', 'friction', 'priority', 'solmix'}:
            raise ValueError(f'Unsupported collision proxy fields: {name}: {fields}')
        for key, value in fields.items():
            if key in ('priority', 'solmix'):
                numeric = isinstance(value, (int, float, np.integer, np.floating))
                if (not numeric or isinstance(value, (bool, np.bool_))
                        or not np.isfinite(value) or value < 0
                        or (key == 'priority' and not isinstance(value, (int, np.integer)))):
                    raise ValueError(f'Invalid collision proxy {key}: {name}: {value}')
                geom.set(key, str(int(value)) if key == 'priority' else str(float(value)))
                continue
            vector = np.asarray(value, dtype=float)
            if (vector.shape != (3,) or not np.isfinite(vector).all()
                    or (key == 'size' and not (vector > 0).all())
                    or (key == 'friction' and (vector < 0).any())):
                raise ValueError(f'Invalid collision proxy {key}: {name}: {value}')
            geom.set(key, ' '.join(map(str, vector)))
    for name, values in (task or {}).get('joint_dynamics', {}).items():
        joint = root.find(f'.//joint[@name="{name}"]')
        if (joint is None or joint.get('type', 'hinge') not in ('hinge', 'slide')
                or name.startswith('g1_')):
            raise ValueError(f'Passive joint dynamics override requires a non-robot hinge/slide: {name}')
        if not values or set(values) - {'damping', 'frictionloss'}:
            raise ValueError(f'Unsupported passive joint dynamics: {name}: {values}')
        for key, value in values.items():
            if not np.isfinite(value) or value < 0:
                raise ValueError(f'Invalid passive joint {key}: {name}: {value}')
            joint.set(key, str(float(value)))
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
    guards = (task or {}).get('dynamic_collision', {}).get('guards', [])
    for name in (task or {}).get('visual_only_bodies', []) + guards:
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
            if name not in guards:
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
                    # Blender's axis-aligned proxies can have sub-microradian
                    # quaternion roundoff. Accept that noise, still reject
                    # rotations that would materially shear a primitive.
                    if not np.allclose(local_scale, np.diag(np.diag(local_scale)), atol=2e-7, rtol=0):
                        raise ValueError(f'XYZ scaling would shear primitive {geom.get("name")}')
                    if geom.get('type') == 'sphere':
                        geom.set('type', 'ellipsoid')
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
    # Supplemental passive contact surfaces, in the scaled body frame. These
    # cover e.g. plush soles and chair arm supports without adding mass.
    for name, geoms in (task or {}).get('support_geoms', {}).items():
        body = root.find(f'.//body[@name="{name}"]')
        if body is None:
            raise ValueError(f'Missing task body for contact supports: {name}')
        for geom in geoms:
            ET.SubElement(body, 'geom', name=geom['name'], type='box',
                          pos=' '.join(map(str, geom['pos'])), size=' '.join(map(str, geom['size'])),
                          mass='0', contype='1', conaffinity='1', group='2', rgba='0 0 0 0')
    from g1_humanoidbench_door import apply_mujoco as apply_door
    apply_door(root, task)
    from g1_humanoidbench_factory_cart import apply_mujoco
    apply_mujoco(root, task)
    from g1_humanoidbench_part_contacts import apply as apply_part_contacts
    apply_part_contacts(root, task)
    from g1_humanoidbench_r08_handle import apply_mujoco as apply_r08_handle
    apply_r08_handle(root, task)
    from g1_humanoidbench_r10_cart import apply_mujoco as apply_r10_cart
    apply_r10_cart(root, task)
    from g1_humanoidbench_h07_washer import apply_mujoco as apply_h07_washer
    apply_h07_washer(root, task)
    # Direct body surfaces only: a chair's seat/back/arms should grip the hand
    # without changing descendant caster-wheel contacts with the floor. Apply
    # after supplemental proxies have been added so their friction also matches.
    for name, values in (task or {}).get('object_surface_friction', {}).items():
        friction = np.asarray(values, dtype=float)
        if friction.shape != (3,) or not np.isfinite(friction).all() or (friction < 0).any():
            raise ValueError(f'Invalid task surface friction for {name}: {values}')
        body = root.find(f'.//body[@name="{name}"]')
        if body is None:
            raise ValueError(f'Missing surface friction body: {name}')
        for geom in body.findall('geom'):
            if geom.get('contype', '1') == '0' and geom.get('conaffinity', '1') == '0':
                continue
            geom.set('friction', ' '.join(map(str, friction)))
            geom.set('priority', str(max(2, int(geom.get('priority', '0')))))
    # Explicit surface coefficients retain authored contact priorities. This
    # lets a task scale hands and props together without changing mixing rules.
    contact_friction = (task or {}).get('contact_friction', {})
    if set(contact_friction) - {'hands', 'objects'}:
        raise ValueError(f'Unsupported task contact friction: {contact_friction}')

    def set_surface_friction(geoms, values, label):
        friction = np.asarray(values, dtype=float)
        if friction.shape != (3,) or not np.isfinite(friction).all() or (friction < 0).any():
            raise ValueError(f'Invalid surface contact friction for {label}: {values}')
        count = 0
        for geom in geoms:
            if geom.get('contype', '1') == '0' and geom.get('conaffinity', '1') == '0':
                continue
            geom.set('friction', ' '.join(map(str, friction)))
            count += 1
        if not count:
            raise ValueError(f'Missing contact surfaces for {label}')

    for name, values in contact_friction.get('objects', {}).items():
        body = root.find(f'.//body[@name="{name}"]')
        if body is None or name not in (task or {}).get('objects', []):
            raise ValueError(f'Missing task contact friction body: {name}')
        set_surface_friction(body.iter('geom'), values, name)
    if 'hands' in contact_friction:
        hand_geoms = [geom for body in root.findall('.//worldbody//body')
                      if body.get('name', '').startswith('g1_')
                      for geom in body.findall('geom')
                      if '_hand_' in body.get('name', '')
                      or '_hand_palm_' in geom.get('mesh', '')]
        set_surface_friction(hand_geoms, contact_friction['hands'], 'G1 hands')
    from g1_humanoidbench_i10_box_contact import apply_mujoco as apply_i10_box_contact
    apply_i10_box_contact(root, task)
    return dict(scales)


def apply_usd_model_overrides(engine):
    """Scale the original visual offset before applying the live body pose."""
    from pxr import Gf, UsdGeom
    from g1_humanoidbench_door import apply_usd as apply_door
    apply_door(engine)
    from g1_humanoidbench_factory_cart import apply_usd
    apply_usd(engine)
    from g1_humanoidbench_r08_handle import apply_usd as apply_r08_handle
    apply_r08_handle(engine)
    from g1_humanoidbench_r10_cart import apply_usd as apply_r10_cart
    apply_r10_cart(engine)
    translations = (engine.env.task or {}).get('visual_geom_translations', {})
    previous_translations = getattr(engine, 'task_visual_geom_translations', {})
    if translations != previous_translations:
        baseline = getattr(engine, '_visual_translation_baseline', {})
        for name in translations.keys() | previous_translations.keys():
            change = translations.get(name, previous_translations.get(name))
            path = change['usd_path']
            prim = engine.stage.GetPrimAtPath(path)
            if not prim:
                raise ValueError(f'Missing render visual for translation: {path}')
            xf = UsdGeom.Xformable(prim)
            if path not in baseline:
                baseline[path] = xf.GetLocalTransformation()
            matrix = Gf.Matrix4d(baseline[path])
            if name in translations:
                gid = engine.env.model.geom(name).id
                bid = int(engine.env.model.geom_bodyid[gid])
                offset = next(offset for body, _, offset in engine.entries if body == bid)
                # The direct USD parent includes the body's export offset.
                expected_parent = '/World/Bodies/' + engine.env.model.body(bid).name
                if str(prim.GetParent().GetPath()) != expected_parent:
                    raise ValueError(f'Visual translation expects a direct body child: {path}')
                delta = offset.GetInverse().TransformDir(Gf.Vec3d(*change['offset']))
                matrix = matrix * Gf.Matrix4d().SetTranslate(delta)
            xf.MakeMatrixXform().Set(matrix)
        engine._visual_translation_baseline = baseline
        engine.task_visual_geom_translations = copy.deepcopy(translations)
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
