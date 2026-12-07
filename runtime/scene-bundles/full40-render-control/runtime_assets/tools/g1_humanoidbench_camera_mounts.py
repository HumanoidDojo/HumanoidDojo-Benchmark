"""Reuse the existing D405 CAD assembly in HumanoidBench's G1 render assets."""
import copy
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from g1_wrist_camera_mounts import MOUNTS, attach_mounts, vector

CONFIG = json.loads((MOUNTS/'wrist_cameras.json').read_text())


def _rotation(quat):
    q = np.asarray(quat, dtype=float)
    return Rotation.from_quat(q[[1, 2, 3, 0]])


def attach_camera_mounts(env, appearance_profile='original'):
    """Compile camera visuals and reviewed task-only prop structures.

    Called immediately after SceneEnv construction, before adapters/renderers
    cache model IDs. Source MJCF and USD exports are never rewritten.
    """
    from g1_humanoidbench_tasks import apply_model_overrides, scale_vector, inertia_tensor, scaled_inertia
    from g1_humanoidbench_r08_handle import TASK_FIELD, inertia_parameters, height_addition_for_structure
    from g1_humanoidbench_r10_cart import BODY_NAMES as CART_BODIES, add_catalog_entry
    from g1_scene_appearance import profile_config
    from g1_scene_appearance_mjcf import prepare_mujoco_xml
    appearance = profile_config(env.scene, appearance_profile)
    appearance_key = (appearance['profile'], appearance['config_sha256'], appearance['asset_signature'])
    scales = (env.task or {}).get('object_scales', {})
    scene_poses = (env.task or {}).get('scene_object_poses', {})
    friction = (env.task or {}).get('object_friction', {})
    surface_friction = (env.task or {}).get('object_surface_friction', {})
    contact_friction = (env.task or {}).get('contact_friction', {})
    joint_dynamics = (env.task or {}).get('joint_dynamics', {})
    collision_overrides = (env.task or {}).get('collision_geom_overrides', {})
    visual_translations = (env.task or {}).get('visual_geom_translations', {})
    fixed_subtrees = (env.task or {}).get('fixed_background_subtrees', {})
    collision_profile = (env.task or {}).get('collision_profile', {})
    grasp_assist = (env.task or {}).get('grasp_assist', {})
    supports = (env.task or {}).get('support_geoms', {})
    disabled = (env.task or {}).get('disabled_free_bodies', [])
    previous_disabled = getattr(env, 'model_disabled_free_bodies', [])
    fixed = (env.task or {}).get('fixed_free_bodies', [])
    previous_fixed = getattr(env, 'model_fixed_free_bodies', [])
    visual_only = (env.task or {}).get('visual_only_bodies', [])
    dynamic_collision = (env.task or {}).get('dynamic_collision', {})
    previous_visual_only = getattr(env, 'model_visual_only_bodies', [])
    previous_scales = getattr(env, 'model_object_scales', {})
    horizontal_handle = bool((env.task or {}).get('horizontal_door_handle', False))
    previous_horizontal_handle = getattr(env, 'model_horizontal_door_handle', False)
    cart_structures = (env.task or {}).get('cart_structure_overrides', {})
    cart_steering = (env.task or {}).get('cart_steering_overrides', {})
    part_contacts = (env.task or {}).get('part_contact_profile')
    part_friction = (env.task or {}).get('part_friction_profile', {})
    handle_structures = (env.task or {}).get(TASK_FIELD, {})
    previous_handles = getattr(env, 'model_basket_handle_structures', {})
    shopping_cart = (env.task or {}).get('shopping_cart', {})
    previous_cart = getattr(env, 'model_shopping_cart', {})
    i10_box_contact = (env.task or {}).get('i10_box_contact', {})
    for structure in (handle_structures, previous_handles):
        height_addition_for_structure(structure)
    if (getattr(env, 'wrist_camera_profile', None) == CONFIG['profile']
            and previous_scales == scales
            and getattr(env, 'model_scene_object_poses', {}) == scene_poses
            and getattr(env, 'model_object_friction', {}) == friction
            and getattr(env, 'model_object_surface_friction', {}) == surface_friction
            and getattr(env, 'model_contact_friction', {}) == contact_friction
            and getattr(env, 'model_joint_dynamics', {}) == joint_dynamics
            and getattr(env, 'model_collision_geom_overrides', {}) == collision_overrides
            and getattr(env, 'model_visual_geom_translations', {}) == visual_translations
            and getattr(env, 'model_fixed_background_subtrees', {}) == fixed_subtrees
            and getattr(env, 'model_collision_profile', {}) == collision_profile
            and getattr(env, 'model_grasp_assist', {}) == grasp_assist
            and getattr(env, 'model_support_geoms', {}) == supports
            and previous_disabled == disabled and previous_fixed == fixed
            and previous_visual_only == visual_only
            and getattr(env, 'model_dynamic_collision', {}) == dynamic_collision
            and previous_horizontal_handle == horizontal_handle
            and getattr(env, 'model_cart_structures', {}) == cart_structures
            and getattr(env, 'model_cart_steering', {}) == cart_steering
            and getattr(env, 'model_part_contacts', None) == part_contacts
            and getattr(env, 'model_part_friction', {}) == part_friction
            and previous_handles == handle_structures
            and previous_cart == shopping_cart
            and getattr(env, 'model_i10_box_contact', {}) == i10_box_contact
            and getattr(env, 'model_appearance_key', None) == appearance_key):
        return
    source = Path(env.xml_path)
    root = ET.parse(source).getroot()
    compiler = root.find('compiler')
    for asset in root.findall('asset/*'):
        if 'file' in asset.attrib:
            directory = ''
            if compiler is not None:
                directory = compiler.get('meshdir' if asset.tag == 'mesh' else 'texturedir', '')
            asset.set('file', str((source.parent/directory/asset.get('file')).resolve()))
    if compiler is not None:
        compiler.attrib.pop('meshdir', None)
        compiler.attrib.pop('texturedir', None)
    template = ET.fromstring('<mujoco><asset/><worldbody>'
                             '<body name="left_wrist_yaw_link"/>'
                             '<body name="right_wrist_yaw_link"/>'
                             '</worldbody></mujoco>')
    attach_mounts(template)
    for mesh in template.findall('asset/mesh'):
        mesh.set('file', str(MOUNTS/Path(mesh.get('file')).name))
        root.find('asset').append(mesh)

    def flatten(node, target, pos, rotation):
        for element in node:
            if element.tag not in ('body', 'geom', 'camera'):
                continue
            local = np.fromstring(element.get('pos', '0 0 0'), sep=' ')
            location = pos+rotation.apply(local)
            orientation = rotation*_rotation(np.fromstring(element.get('quat', '1 0 0 0'), sep=' '))
            if element.tag == 'body':
                flatten(element, target, location, orientation)
            else:
                visual = copy.deepcopy(element)
                visual.set('name', 'hb_d405_'+element.get('name'))
                visual.set('pos', vector(location))
                visual.set('quat', vector(orientation.as_quat()[[3, 0, 1, 2]]))
                target.append(visual)

    for side, cfg in CONFIG['sides'].items():
        wrist = root.find(f'.//body[@name="g1_{cfg["parent_body"]}"]')
        if wrist is None:
            raise ValueError(f'Missing G1 {side} wrist for D405 assembly')
        flatten(template.find(f'.//body[@name="{cfg["parent_body"]}"]'),
                wrist, np.zeros(3), Rotation.identity())
    apply_model_overrides(root, env.task)
    prepare_mujoco_xml(root, appearance)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    from g1_humanoidbench_i10_box_contact import sync_solver_parameters as sync_i10_box_contact
    sync_i10_box_contact(model, env.task)
    old = env.model
    # Visual-only props can include articulated basket handles. Count actual
    # joint dimensions by name rather than assuming one free joint per prop.
    old_joints = {old.joint(j).name: (7, 6) if old.jnt_type[j] == 0 else
                  (4, 3) if old.jnt_type[j] == 1 else (1, 1) for j in range(old.njnt)}
    new_joints = {model.joint(j).name: (7, 6) if model.jnt_type[j] == 0 else
                  (4, 3) if model.jnt_type[j] == 1 else (1, 1) for j in range(model.njnt)}
    allowed_bodies = set(disabled + fixed + visual_only + previous_disabled + previous_fixed + previous_visual_only
                         + dynamic_collision.get('guards', [])
                         + getattr(env, 'model_dynamic_collision', {}).get('guards', []))
    allowed_bodies.update(fixed_subtrees)
    allowed_bodies.update(getattr(env, 'model_fixed_background_subtrees', {}))
    if shopping_cart or previous_cart:
        allowed_bodies.update(CART_BODIES)
    def authorized_joint(m, name):
        body = int(m.jnt_bodyid[m.joint(name).id])
        while body:
            if m.body(body).name in allowed_bodies:
                return True
            body = int(m.body_parentid[body])
        return False
    if (any(not authorized_joint(old, n) for n in old_joints.keys()-new_joints.keys())
            or any(not authorized_joint(model, n) for n in new_joints.keys()-old_joints.keys())):
        raise ValueError('Unexpected joint change outside task physics scope')
    dq = sum(v[0] for n, v in old_joints.items() if n not in new_joints)
    dv = sum(v[1] for n, v in old_joints.items() if n not in new_joints)
    dq -= sum(v[0] for n, v in new_joints.items() if n not in old_joints)
    dv -= sum(v[1] for n, v in new_joints.items() if n not in old_joints)
    old_names = [old.body(i).name for i in range(old.nbody)]
    new_names = [model.body(i).name for i in range(model.nbody)]
    old_cart_bodies = set(CART_BODIES) if previous_cart else set()
    new_cart_bodies = set(CART_BODIES) if shopping_cart else set()
    if (set(new_names)-set(old_names) != new_cart_bodies-old_cart_bodies
            or set(old_names)-set(new_names) != old_cart_bodies-new_cart_bodies):
        raise ValueError('Unexpected body change outside the R10 shopping cart')
    if (model.nbody, model.nq, model.nv, model.nu) != (
            old.nbody+len(new_cart_bodies)-len(old_cart_bodies), old.nq-dq, old.nv-dv, old.nu):
        raise ValueError('Task/camera assets unexpectedly changed model dimensions')
    common_names = [name for name in old_names if name in set(new_names)]
    if common_names != [name for name in new_names if name in set(old_names)]:
        raise ValueError('Task/camera assets unexpectedly reordered existing bodies')
    old_ids = np.array([old.body(name).id for name in common_names], dtype=int)
    new_ids = np.array([model.body(name).id for name in common_names], dtype=int)
    common_index = {name: index for index, name in enumerate(common_names)}
    scaled_bodies = previous_scales.keys() | scales.keys()
    # I06 adds uniform leaf mass without changing the authored centre of mass
    # or principal axes. Check both directions when switching task models.
    door_mass_changes = {}
    if previous_horizontal_handle != horizontal_handle:
        from g1_humanoidbench_door import DOOR_BODY, ADDED_LEAF_MASS_KG
        old_bid, new_bid = old.body(DOOR_BODY).id, model.body(DOOR_BODY).id
        delta = ADDED_LEAF_MASS_KG if horizontal_handle else -ADDED_LEAF_MASS_KG
        expected_mass = old.body_mass[old_bid] + delta
        expected_inertia = old.body_inertia[old_bid] * (expected_mass / old.body_mass[old_bid])
        if (not np.isclose(model.body_mass[new_bid], expected_mass, rtol=1e-12, atol=1e-12)
                or not np.allclose(model.body_inertia[new_bid], expected_inertia,
                                   rtol=1e-12, atol=1e-12)):
            raise ValueError('Unexpected I06 door leaf mass or inertia')
        door_mass_changes[DOOR_BODY] = expected_mass
    # Only this task's reviewed handle may change its physical mass properties.
    # Keep the camera rebuild's strict checks for the robot and all other props.
    handle_bodies = set(previous_handles) | set(handle_structures)
    previous_handle_inertia = inertia_parameters(bool(previous_handles),
        height_addition=height_addition_for_structure(previous_handles))
    new_handle_inertia = inertia_parameters(bool(handle_structures),
        height_addition=height_addition_for_structure(handle_structures))
    for name in handle_bodies:
        bid = old.body(name).id
        for field, expected in previous_handle_inertia.items():
            if not np.allclose(getattr(old, field)[bid], expected, rtol=1e-9, atol=1e-12):
                raise ValueError(f'Unexpected original basket handle {field}')
        for field, expected in new_handle_inertia.items():
            if not np.allclose(getattr(model, field)[bid], expected, rtol=1e-9, atol=1e-12):
                raise ValueError(f'Unexpected rebuilt basket handle {field}')
    for field in ('body_mass', 'body_ipos'):
        expected = getattr(old, field)[old_ids].copy()
        for name in scaled_bodies:
            bid = common_index[name]
            ratio = scale_vector(scales.get(name, 1.))/scale_vector(previous_scales.get(name, 1.))
            expected[bid] *= np.prod(ratio) if field == 'body_mass' else ratio
        for name in handle_bodies:
            expected[common_index[name]] = new_handle_inertia[field]
        if field == 'body_mass':
            for name, mass in door_mass_changes.items():
                expected[common_index[name]] = mass
        unchanged = (np.allclose(getattr(model, field)[new_ids], expected, rtol=1e-10, atol=1e-12)
                     if previous_scales or scales or handle_bodies or door_mass_changes
                     else np.array_equal(getattr(model, field)[new_ids], expected))
        if not unchanged:
            raise ValueError(f'Camera/task assets unexpectedly changed {field}')
    unscaled = np.ones(len(common_names), dtype=bool)
    for name in handle_bodies:
        unscaled[common_index[name]] = False
    for name in scaled_bodies:
        bid = old.body(name).id
        unscaled[common_index[name]] = False
        ratio = scale_vector(scales.get(name, 1.))/scale_vector(previous_scales.get(name, 1.))
        expected = scaled_inertia(inertia_tensor(old.body_inertia[bid], old.body_iquat[bid]), ratio)
        actual = inertia_tensor(model.body_inertia[bid], model.body_iquat[bid])
        if not np.allclose(actual, expected, rtol=1e-9, atol=1e-12):
            raise ValueError(f'Task assets unexpectedly changed inertia for {name}')
    for field in ('body_inertia', 'body_iquat'):
        mask = unscaled.copy()
        if field == 'body_inertia':
            for name in door_mass_changes:
                mask[common_index[name]] = False
        if not np.array_equal(getattr(model, field)[new_ids][mask], getattr(old, field)[old_ids][mask]):
            raise ValueError(f'Camera/task assets unexpectedly changed {field}')
    # Rebuild the two mechanisms that cache geom IDs; new visual geoms shift IDs.
    from humanoidbench.magnetic_board import MagneticBoard
    from humanoidbench.whiteboard import Whiteboard
    env.close()
    env.proximity_collision = None
    env.model, env.data = model, mujoco.MjData(model)
    env.magnet, env.whiteboard = MagneticBoard(model), Whiteboard(model)
    if hasattr(env, '_layout_base'):
        # SceneEnv now restores model arrays on reset. The rebuilt model has
        # added camera geoms (and may remove/scale task geoms), so its baseline
        # must be captured before reset reapplies the authored task layout.
        from humanoidbench.layout import snapshot_model
        env._layout_base = snapshot_model(model)
    env.reset()
    env.wrist_camera_profile = CONFIG['profile']
    env.model_object_scales = dict(scales)
    env.model_scene_object_poses = copy.deepcopy(scene_poses)
    env.model_object_friction = copy.deepcopy(friction)
    env.model_object_surface_friction = copy.deepcopy(surface_friction)
    env.model_contact_friction = copy.deepcopy(contact_friction)
    env.model_joint_dynamics = copy.deepcopy(joint_dynamics)
    env.model_collision_geom_overrides = copy.deepcopy(collision_overrides)
    env.model_visual_geom_translations = copy.deepcopy(visual_translations)
    env.model_fixed_background_subtrees = copy.deepcopy(fixed_subtrees)
    env.model_collision_profile = copy.deepcopy(collision_profile)
    env.model_grasp_assist = copy.deepcopy(grasp_assist)
    env.model_support_geoms = copy.deepcopy(supports)
    env.model_disabled_free_bodies = list(disabled)
    env.model_fixed_free_bodies = list(fixed)
    env.model_visual_only_bodies = list(visual_only)
    env.model_dynamic_collision = copy.deepcopy(dynamic_collision)
    env.model_horizontal_door_handle = horizontal_handle
    env.model_cart_structures = copy.deepcopy(cart_structures)
    env.model_cart_steering = copy.deepcopy(cart_steering)
    env.model_part_contacts = copy.deepcopy(part_contacts)
    env.model_part_friction = copy.deepcopy(part_friction)
    env.model_basket_handle_structures = copy.deepcopy(handle_structures)
    env.model_shopping_cart = copy.deepcopy(shopping_cart)
    env.model_i10_box_contact = copy.deepcopy(i10_box_contact)
    add_catalog_entry(env)
    env.model_appearance_profile = appearance['profile']
    env.model_appearance_key = appearance_key
    if dynamic_collision:
        from g1_humanoidbench_regions import ProximityCollision
        env.proximity_collision = ProximityCollision(env)
        mujoco.mj_forward(env.model, env.data)


class WristCameraMarkers:
    """Optical centers and forward arrows added only to the operator's scene."""
    def __init__(self, model, data):
        self.model, self.data = model, data

    def __call__(self, scene):
        from g1_humanoidbench_cameras import camera_rigs, world_camera
        for name, color in (('left_wrist', (.1, .95, 1., 1.)),
                            ('right_wrist', (1., .25, .8, 1.))):
            if scene.ngeom+2 > scene.maxgeom:
                break
            eye, forward, up = world_camera(self.model, self.data, camera_rigs()[name])
            point, arrow = scene.geoms[scene.ngeom:scene.ngeom+2]
            mujoco.mjv_initGeom(point, mujoco.mjtGeom.mjGEOM_SPHERE,
                               np.full(3, .006), eye, np.eye(3).ravel(), np.array(color))
            point.label = ''
            mujoco.mjv_initGeom(arrow, mujoco.mjtGeom.mjGEOM_ARROW,
                               np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array(color))
            mujoco.mjv_connector(arrow, mujoco.mjtGeom.mjGEOM_ARROW, .004,
                                 eye, eye+.12*forward)
            scene.ngeom += 2


def attach_usd_camera_mounts(stage, model):
    """Add render-only hardware under the existing tracked USD wrist bodies."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt
    for gid in range(model.ngeom):
        name = model.geom(gid).name or ''
        if not name.startswith('hb_d405_'):
            continue
        body = model.body(int(model.geom_bodyid[gid])).name
        parent = '/World/Robot/'+body
        if not stage.GetPrimAtPath(parent):
            raise ValueError(f'Missing USD wrist {parent}')
        path = parent+'/'+name.replace('-', 'n')
        kind = model.geom_type[gid]
        scale = None
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            mid = int(model.geom_dataid[gid])
            va, vn = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
            fa, fn = model.mesh_faceadr[mid], model.mesh_facenum[mid]
            shape = UsdGeom.Mesh.Define(stage, path)
            shape.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(model.mesh_vert[va:va+vn].copy()))
            shape.CreateFaceVertexCountsAttr([3]*int(fn))
            shape.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(model.mesh_face[fa:fa+fn].flatten().copy()))
            shape.CreateSubdivisionSchemeAttr('none')
            shape.CreateDoubleSidedAttr(True)
        elif kind == mujoco.mjtGeom.mjGEOM_BOX:
            shape = UsdGeom.Cube.Define(stage, path)
            shape.CreateSizeAttr(2.)
            scale = model.geom_size[gid]
        elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            shape = UsdGeom.Cylinder.Define(stage, path)
            shape.CreateRadiusAttr(float(model.geom_size[gid, 0]))
            shape.CreateHeightAttr(float(2*model.geom_size[gid, 1]))
            shape.CreateAxisAttr('Z')
        else:
            raise ValueError(f'Unsupported D405 visual geometry: {kind}')
        q = model.geom_quat[gid]
        transform = Gf.Matrix4d().SetRotate(Gf.Quatd(float(q[0]), Gf.Vec3d(*map(float, q[1:]))))
        transform.SetTranslateOnly(Gf.Vec3d(*map(float, model.geom_pos[gid])))
        if scale is not None:
            transform = Gf.Matrix4d().SetScale(Gf.Vec3d(*map(float, scale)))*transform
        UsdGeom.Xformable(shape).AddTransformOp().Set(transform)
        material = UsdShade.Material.Define(stage, path+'/Material')
        shader = UsdShade.Shader.Define(stage, path+'/Material/Surface')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(*map(float, model.geom_rgba[gid, :3])))
        shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.45)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(material)
