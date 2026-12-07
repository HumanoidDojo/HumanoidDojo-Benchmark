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


def attach_camera_mounts(env, appearance_profile='original', *, mesh_dir=MOUNTS):
    """Compile camera visuals and task prop sizing without extra bodies or DOFs.

    Called immediately after SceneEnv construction, before adapters/renderers
    cache model IDs. Source MJCF and USD exports are never rewritten.
    """
    from g1_humanoidbench_tasks import apply_model_overrides, scale_vector, inertia_tensor, scaled_inertia
    from g1_scene_appearance import profile_config
    from g1_scene_appearance_mjcf import prepare_mujoco_xml
    appearance = profile_config(env.scene, appearance_profile)
    appearance_key = (appearance['profile'], appearance['config_sha256'], appearance['asset_signature'])
    scales = (env.task or {}).get('object_scales', {})
    supports = (env.task or {}).get('support_geoms', {})
    disabled = (env.task or {}).get('disabled_free_bodies', [])
    previous_disabled = getattr(env, 'model_disabled_free_bodies', [])
    fixed = (env.task or {}).get('fixed_free_bodies', [])
    previous_fixed = getattr(env, 'model_fixed_free_bodies', [])
    visual_only = (env.task or {}).get('visual_only_bodies', [])
    previous_visual_only = getattr(env, 'model_visual_only_bodies', [])
    previous_scales = getattr(env, 'model_object_scales', {})
    horizontal_handle = (env.task or {}).get('horizontal_door_handle', False)
    previous_handle = getattr(env, 'model_horizontal_door_handle', False)
    cart_structures = (env.task or {}).get('cart_structure_overrides', {})
    if (getattr(env, 'wrist_camera_profile', None) == CONFIG['profile']
            and previous_scales == scales
            and getattr(env, 'model_support_geoms', {}) == supports
            and previous_disabled == disabled and previous_fixed == fixed
            and previous_visual_only == visual_only
            and previous_handle == horizontal_handle
            and getattr(env, 'model_cart_structures', {}) == cart_structures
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
        mesh.set('file', str(mesh_dir/Path(mesh.get('file')).name))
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
    old = env.model
    # Visual-only props can include articulated basket handles. Count actual
    # joint dimensions by name rather than assuming one free joint per prop.
    old_joints = {old.joint(j).name: (7, 6) if old.jnt_type[j] == 0 else
                  (4, 3) if old.jnt_type[j] == 1 else (1, 1) for j in range(old.njnt)}
    new_joints = {model.joint(j).name: (7, 6) if model.jnt_type[j] == 0 else
                  (4, 3) if model.jnt_type[j] == 1 else (1, 1) for j in range(model.njnt)}
    allowed_bodies = set(disabled + fixed + visual_only + previous_disabled + previous_fixed + previous_visual_only)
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
    if (model.nbody, model.nq, model.nv, model.nu) != (old.nbody, old.nq-dq, old.nv-dv, old.nu):
        raise ValueError('Task/camera assets unexpectedly changed model dimensions')
    scaled_bodies = previous_scales.keys() | scales.keys()
    # A task switch can add or remove the I06 leaf mass. Validate its mass
    # and principal moments separately, keeping the exact checks on other bodies.
    constant_density = np.ones(old.nbody, dtype=bool)
    if previous_handle != horizontal_handle:
        from g1_humanoidbench_door import DOOR_BODY, ADDED_LEAF_MASS_KG
        bid = old.body(DOOR_BODY).id
        constant_density[bid] = False
        delta = ADDED_LEAF_MASS_KG if horizontal_handle else -ADDED_LEAF_MASS_KG
        expected_mass = old.body_mass[bid] + delta
        expected_inertia = old.body_inertia[bid] * (expected_mass / old.body_mass[bid])
        if (not np.isclose(model.body_mass[bid], expected_mass, rtol=1e-12, atol=1e-12)
                or not np.allclose(model.body_inertia[bid], expected_inertia, rtol=1e-12, atol=1e-12)):
            raise ValueError('Unexpected I06 door leaf mass or inertia')
    for field in ('body_mass', 'body_ipos'):
        expected = getattr(old, field).copy()
        for name in scaled_bodies:
            bid = old.body(name).id
            ratio = scale_vector(scales.get(name, 1.))/scale_vector(previous_scales.get(name, 1.))
            expected[bid] *= np.prod(ratio) if field == 'body_mass' else ratio
        actual = getattr(model, field)
        if field == 'body_mass':
            actual, expected = actual[constant_density], expected[constant_density]
        unchanged = (np.allclose(actual, expected, rtol=1e-10, atol=1e-12)
                     if previous_scales or scales else np.array_equal(actual, expected))
        if not unchanged:
            raise ValueError(f'Camera/task assets unexpectedly changed {field}')
    unscaled = np.ones(old.nbody, dtype=bool)
    for name in scaled_bodies:
        bid = old.body(name).id
        unscaled[bid] = False
        ratio = scale_vector(scales.get(name, 1.))/scale_vector(previous_scales.get(name, 1.))
        expected = scaled_inertia(inertia_tensor(old.body_inertia[bid], old.body_iquat[bid]), ratio)
        actual = inertia_tensor(model.body_inertia[bid], model.body_iquat[bid])
        if not np.allclose(actual, expected, rtol=1e-9, atol=1e-12):
            raise ValueError(f'Task assets unexpectedly changed inertia for {name}')
    for field in ('body_inertia', 'body_iquat'):
        mask = unscaled & constant_density if field == 'body_inertia' else unscaled
        if not np.array_equal(getattr(model, field)[mask], getattr(old, field)[mask]):
            raise ValueError(f'Camera/task assets unexpectedly changed {field}')
    # Rebuild the two mechanisms that cache geom IDs; new visual geoms shift IDs.
    from humanoidbench.magnetic_board import MagneticBoard
    from humanoidbench.whiteboard import Whiteboard
    env.close()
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
    env.model_support_geoms = copy.deepcopy(supports)
    env.model_disabled_free_bodies = list(disabled)
    env.model_fixed_free_bodies = list(fixed)
    env.model_visual_only_bodies = list(visual_only)
    env.model_horizontal_door_handle = horizontal_handle
    env.model_cart_structures = copy.deepcopy(cart_structures)
    env.model_appearance_profile = appearance['profile']
    env.model_appearance_key = appearance_key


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
