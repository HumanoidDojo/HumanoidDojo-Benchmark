"""R10-only metal shopping trolley, shared by MuJoCo and the Isaac USD mirror.

The cart frame has a free joint; its two rear wheels roll on passive axles and
its two front wheels also have passive caster swivels. Nothing constrains the
frame to a rail, to the floor or to its initial heading. Local +X is forward,
with the push handle behind the basket at X=-.37, Z=.91 metres.

Call ``apply_mujoco`` before compiling and ``apply_usd`` after constructing the
render mirror. The latter adds a tracked USD root for every new physical body
and copies the compiled visual primitives, including each wheel's live pose.
The Isaac stage remains render-only, as in the existing DualEngine workflow.
"""
import math
import xml.etree.ElementTree as ET

import numpy as np


PROFILE = 'r10-metal-shopping-cart-v1-20261123'
HAND_BOX_CONTACT_PROFILE = 'r10-hand-box-friction-v1-20261123'
HAND_BOX_PAIR_PREFIX = 'R10_hand_box_contact_'
HAND_BOX_FRICTION = (2., .03, .002)
_BOX_GEOMS = {'R20': 'retail_c1298', 'R23': 'retail_c1300'}
TASK_FIELD = 'shopping_cart'
BODY = CART_BODY = 'R10_shopping_cart'
WHEEL_RADIUS = .055
BASKET_FLOOR_Z = .55
BASKET_RIM_Z = .82
HANDLE_LOCAL = (-.37, 0., .91)
PUSH_HANDLE_SITE = 'R10_shopping_cart_push_handle'
WHEEL_NAMES = tuple(f'R10_cart_wheel_{end}_{side}'
                    for end in ('rear', 'front') for side in ('left', 'right'))
CASTER_NAMES = tuple(f'R10_cart_caster_front_{side}' for side in ('left', 'right'))
BODY_NAMES = (BODY,) + WHEEL_NAMES + CASTER_NAMES
FREE_JOINT = 'R10_cart_free'
JOINT_NAMES = ((FREE_JOINT,)
               + tuple(name + '_spin' for name in WHEEL_NAMES)
               + tuple(name + '_swivel' for name in CASTER_NAMES))
CART_QPOS_DIMS = 13
CART_DOF_DIMS = 12
_MATERIALS = {
    'steel': ((.58, .62, .65, 1.), .82, .22),
    'wire': ((.67, .70, .72, 1.), .86, .20),
    'grip': ((.075, .085, .09, 1.), .0, .64),
    'tire': ((.055, .06, .065, 1.), .0, .74),
    'hub': ((.38, .41, .44, 1.), .75, .28),
}


def _text(values):
    return ' '.join(format(float(v), '.15g') for v in np.ravel(values))


def configure_task(scene, task):
    """Validate metadata authored by the R10 task configuration only."""
    if scene != 'retail' or task.get('id') != 'R10' or not task.get(TASK_FIELD):
        return
    config = task[TASK_FIELD]
    config.setdefault('profile', PROFILE)
    config.setdefault('body', BODY)
    config.setdefault('local_forward', [1., 0., 0.])
    config.setdefault('basket_floor_z', BASKET_FLOOR_Z)
    config.setdefault('basket_rim_z', BASKET_RIM_Z)
    config.setdefault('handle_local', list(HANDLE_LOCAL))
    config.setdefault('hand_box_contact', {
        'profile': HAND_BOX_CONTACT_PROFILE,
        'friction': list(HAND_BOX_FRICTION), 'condim': 6})
    task['disabled_free_bodies'] = sorted(set(task.get('disabled_free_bodies', []))
                                        | {'R_scanner', 'R_barcode_box'})
    _configuration(task)


def _configuration(task):
    config = (task or {}).get(TASK_FIELD)
    if not config:
        return None
    if task.get('id') != 'R10' or config.get('profile', PROFILE) != PROFILE:
        raise ValueError('The shopping-cart asset is reserved for retail task R10')
    if config.get('body', BODY) != BODY:
        raise ValueError('R10 shopping-cart body name must remain stable')
    position = np.asarray(config.get('position', [0., 0., 0.]), dtype=float)
    yaw = float(config.get('yaw_deg', 0.))
    if position.shape != (3,) or not np.isfinite(position).all() or not np.isfinite(yaw):
        raise ValueError('R10 shopping-cart position/yaw must be finite')
    contact = config.get('hand_box_contact', {})
    friction = np.asarray(contact.get('friction', HAND_BOX_FRICTION), dtype=float)
    if (contact.get('profile', HAND_BOX_CONTACT_PROFILE) != HAND_BOX_CONTACT_PROFILE
            or contact.get('condim', 6) != 6 or friction.shape != (3,)
            or not np.isfinite(friction).all() or (friction < 0).any()):
        raise ValueError('Invalid R10 hand-box contact profile')
    return config


def _hand_box_pairs(root, config):
    """Override only hand/cargo friction, without altering either geom.

    SONIC assigns priority 2 to the hands, which would otherwise mask a box
    friction edit. Explicit pairs keep every other object/surface interaction
    unchanged. Names are stable across camera rebuilds and repeated calls.
    """
    contact = root.find('contact')
    if contact is not None:
        for pair in list(contact.findall('pair')):
            if pair.get('name', '').startswith(HAND_BOX_PAIR_PREFIX):
                contact.remove(pair)
    hands = []
    geom_names = {g.get('name') for g in root.iter('geom') if g.get('name')}
    for body in root.iter('body'):
        name = body.get('name', '')
        if not name.startswith('g1_'):
            continue
        for index, geom in enumerate(body.findall('geom')):
            if (not int(geom.get('contype', '1'))
                    or not ('_hand_' in name or '_hand_palm_' in geom.get('mesh', ''))):
                continue
            if not geom.get('name'):
                generated = f'R10_contact_{name}_{index}'
                if generated in geom_names:
                    raise ValueError(f'R10 hand geom name already exists: {generated}')
                geom.set('name', generated)
                geom_names.add(generated)
            hands.append(geom.get('name'))
    # Region/layout probes legitimately construct the scene without a robot.
    if not hands:
        return
    for body, geom in _BOX_GEOMS.items():
        if root.find(f'.//body[@name="{body}"]/geom[@name="{geom}"]') is None:
            raise ValueError(f'Missing R10 cargo collision geom: {body}/{geom}')
    if contact is None:
        contact = ET.SubElement(root, 'contact')
    sliding, torsional, rolling = config.get('hand_box_contact', {}).get(
        'friction', HAND_BOX_FRICTION)
    # These match the source scene's existing hand/box solver parameters.
    # SONIC's shorter hand time constant is copied after adapter setup below.
    for hand in hands:
        for box, geom in _BOX_GEOMS.items():
            ET.SubElement(contact, 'pair', name=HAND_BOX_PAIR_PREFIX + hand + '_' + box,
                          geom1=hand, geom2=geom, condim='6',
                          friction=_text((sliding, sliding, torsional, rolling, rolling)),
                          solref='.008 1', solimp='.95 .99 .001 .5 2', margin='0', gap='0')


def sync_hand_box_solver_parameters(model, task):
    """Preserve SONIC's existing solver softness for the R10-only pairs.

    Call after SONIC has set the hand geom priority/time constant. Friction
    and condim stay authored on the explicit pairs; no geom is modified here.
    """
    config = _configuration(task)
    if config is None:
        return None
    count = 0
    for index in range(model.npair):
        if not model.pair(index).name.startswith(HAND_BOX_PAIR_PREFIX):
            continue
        a, b = int(model.pair_geom1[index]), int(model.pair_geom2[index])
        hand, box = (b, a) if model.geom(a).name in _BOX_GEOMS.values() else (a, b)
        if (model.geom(box).name not in _BOX_GEOMS.values()
                or model.geom_priority[hand] <= model.geom_priority[box]):
            raise ValueError('R10 hand-box solver sync requires SONIC hand priority')
        model.pair_solref[index] = model.geom_solref[hand]
        model.pair_solimp[index] = model.geom_solimp[hand]
        model.pair_margin[index] = max(model.geom_margin[hand], model.geom_margin[box])
        model.pair_gap[index] = max(model.geom_gap[hand], model.geom_gap[box])
        count += 1
    if count != 32:
        raise ValueError('R10 requires 32 hand-box contact pairs; rebuild the physics model')
    return dict(profile=HAND_BOX_CONTACT_PROFILE, pairs=count,
                friction=list(config.get('hand_box_contact', {}).get('friction', HAND_BOX_FRICTION)),
                condim=6)


def _geom(body, name, kind, *, material='steel', contact=False, **attributes):
    properties = dict(name='R10_cart_' + name, type=kind,
                      mass='0', group='1',
                      contype='1' if contact else '0',
                      conaffinity='1' if contact else '0',
                      material='hb_r10_cart_' + material)
    if contact:
        properties.update(friction='.75 .003 .0001', condim='4',
                          solref='.008 1', solimp='.95 .99 .001')
    properties.update({key: _text(value) if isinstance(value, (tuple, list, np.ndarray))
                       else str(value) for key, value in attributes.items()})
    return ET.SubElement(body, 'geom', **properties)


def _rod(body, name, a, b, radius, *, contact=False, material='steel'):
    return _geom(body, name, 'cylinder', fromto=(*a, *b), size=(radius,),
                 contact=contact, material=material)


def _proxy(body, name, position, half_size, *, quaternion=None):
    attrs = dict(pos=position, size=half_size, rgba='0 0 0 0', group='2')
    if quaternion is not None:
        attrs['quat'] = quaternion
    return _geom(body, name + '_contact', 'box', contact=True, **attrs)


def _axis_quaternion(axis, angle):
    sine = math.sin(angle / 2)
    return (math.cos(angle / 2), *(sine * np.asarray(axis, dtype=float)))


def _basket(body):
    # A tapered, open metal wire basket. Proxies coincide with the wire panels;
    # the open top stays unobstructed for reaching and lifting boxed products.
    bottom = ((-.235, -.22, .55), (.315, -.22, .55),
              (.315, .22, .55), (-.235, .22, .55))
    top = ((-.27, -.26, .82), (.35, -.26, .82),
           (.35, .26, .82), (-.27, .26, .82))
    for level, corners, radius in (('bottom', bottom, .004), ('rim', top, .006)):
        for side in range(4):
            _rod(body, f'basket_{level}_{side}', corners[side], corners[(side + 1) % 4],
                 radius, material='wire')
    for side in range(4):
        a0, b0 = np.asarray(bottom[side]), np.asarray(bottom[(side + 1) % 4])
        a1, b1 = np.asarray(top[side]), np.asarray(top[(side + 1) % 4])
        count = 15 if side % 2 == 0 else 12
        for index, fraction in enumerate(np.linspace(0., 1., count)):
            low = a0 + fraction * (b0 - a0)
            high = a1 + fraction * (b1 - a1)
            _rod(body, f'basket_side_{side}_wire_{index}', low, high, .0028,
                 material='wire')
        _rod(body, f'basket_side_{side}_midrail', (a0 + a1) / 2, (b0 + b1) / 2,
             .0035, material='wire')
    for index, y in enumerate(np.linspace(-.22, .22, 12)):
        _rod(body, f'basket_floor_long_{index}', (-.235, y, .55), (.315, y, .55),
             .0028, material='wire')
    for index, x in enumerate(np.linspace(-.235, .315, 15)):
        _rod(body, f'basket_floor_cross_{index}', (x, -.22, .55), (x, .22, .55),
             .0028, material='wire')
    _proxy(body, 'basket_floor', (.04, 0., .545), (.275, .22, .005))
    side_tilt = math.atan2(.04, .27)
    for sign, side in ((-1, 'left'), (1, 'right')):
        _proxy(body, 'basket_' + side, (.04, sign * .24, .685),
               (.30, .004, math.hypot(.27, .04) / 2),
               quaternion=_axis_quaternion((1., 0., 0.), -sign * side_tilt))
    end_tilt = math.atan2(.035, .27)
    for sign, end, x in ((-1, 'rear', -.2525), (1, 'front', .3325)):
        _proxy(body, 'basket_' + end, (x, 0., .685),
               (.004, .24, math.hypot(.27, .035) / 2),
               quaternion=_axis_quaternion((0., 1., 0.), sign * end_tilt))


def _frame(body):
    # Narrow front/larger rear frame and bent high handle uprights match the
    # supplied trolley reference instead of reusing the small hand basket.
    for sign, side in ((-1, 'left'), (1, 'right')):
        y = sign * .235
        _rod(body, f'chassis_{side}', (-.33, y, .13), (.32, y, .13), .014, contact=True)
        points = ((-.32, y, .13), (-.32, y, .24), (-.19, y, .38),
                  (-.20, y, .60), (-.29, y, .84), (-.37, y, .91))
        for index, (a, b) in enumerate(zip(points[:-1], points[1:])):
            _rod(body, f'upright_{side}_{index}', a, b, .014, contact=True)
        _rod(body, f'basket_support_{side}', (-.19, y, .40), (.17, sign * .21, .546),
             .010, contact=True)
        _rod(body, f'lower_rack_side_{side}', (-.27, y * .82, .185),
             (.25, y * .82, .185), .005, material='wire')
    for index, x in enumerate((-.33, .32)):
        _rod(body, f'chassis_cross_{index}', (x, -.235, .13), (x, .235, .13),
             .014, contact=True)
    for index, x in enumerate(np.linspace(-.27, .25, 9)):
        _rod(body, f'lower_rack_cross_{index}', (x, -.193, .185), (x, .193, .185),
             .0035, material='wire')
    _rod(body, 'handle_bar', (-.37, -.235, .91), (-.37, .235, .91),
         .019, contact=True, material='grip')
    for side, y in (('left', -.18), ('right', .18), ('center', 0.)):
        ET.SubElement(body, 'site', name='R10_cart_handle_' + side,
                      pos=_text((-.37, y, .91)), size='.012', rgba='0 0 0 0', group='5')
    ET.SubElement(body, 'site', name=PUSH_HANDLE_SITE, pos=_text(HANDLE_LOCAL),
                  size='.019', rgba='0 0 0 0', group='5')


def _wheel(parent, end, side, position):
    name = f'R10_cart_wheel_{end}_{side}'
    wheel = ET.SubElement(parent, 'body', name=name, pos=_text(position))
    ET.SubElement(wheel, 'joint', name=name + '_spin', type='hinge',
                  axis='0 1 0', damping='.001', frictionloss='.002', armature='.00002')
    ET.SubElement(wheel, 'inertial', pos='0 0 0', mass='.28',
                  diaginertia='.000229 .000424 .000229')
    axle_rotation = (math.sqrt(.5), math.sqrt(.5), 0., 0.)
    tire = _geom(wheel, f'tire_{end}_{side}', 'cylinder', contact=True, material='tire',
                 pos=(0., 0., 0.), quat=axle_rotation, size=(WHEEL_RADIUS, .014))
    tire.set('friction', '.95 .002 .00005')
    # Retail floors inherit large rolling friction for general props. Give
    # these actual rotating wheels their own low rolling coefficient while
    # retaining lateral tire grip; bearing drag is authored on each axle.
    tire.set('condim', '6')
    tire.set('priority', '1')
    for sign, hub_side in ((-1, 'inner'), (1, 'outer')):
        _geom(wheel, f'hub_{end}_{side}_{hub_side}', 'cylinder', material='hub',
              pos=(0., sign * .0145, 0.), quat=axle_rotation, size=(.026, .0015))
    return wheel


def _wheels(frame):
    for side, y in (('left', -.235), ('right', .235)):
        # Rear wheel forks are fixed to the frame, but their axles rotate.
        _wheel(frame, 'rear', side, (-.31, y, .057))
        for sign, fork_side in ((-1, 'a'), (1, 'b')):
            _rod(frame, f'rear_fork_{side}_{fork_side}', (-.31, y + sign * .021, .057),
                 (-.31, y + sign * .021, .13), .005)
        # Positive caster trail permits natural steering. Both caster swivels
        # and all four wheel-spin joints start aligned with local +X.
        caster_name = 'R10_cart_caster_front_' + side
        caster = ET.SubElement(frame, 'body', name=caster_name, pos=_text((.31, y, .112)))
        ET.SubElement(caster, 'joint', name=caster_name + '_swivel', type='hinge',
                      axis='0 0 1', damping='.035', frictionloss='.012', armature='.00001')
        ET.SubElement(caster, 'inertial', pos='-.009 0 -.018', mass='.14',
                      diaginertia='.000065 .000065 .000045')
        _geom(caster, f'caster_mount_{side}', 'cylinder', size=(.024, .012), pos=(0., 0., 0.))
        for sign, fork_side in ((-1, 'a'), (1, 'b')):
            _rod(caster, f'front_fork_{side}_{fork_side}', (0., sign * .021, -.004),
                 (-.022, sign * .021, -.055), .005)
        _wheel(caster, 'front', side, (-.022, 0., -.055))


def apply_mujoco(root, task):
    """Install the R10 cart and its isolated hand/cargo contact profile."""
    config = _configuration(task)
    if config is None:
        return
    _hand_box_pairs(root, config)
    existing = root.find(f'.//body[@name="{BODY}"]')
    if existing is not None:
        if {node.get('name') for node in existing.iter('body')} != set(BODY_NAMES):
            raise ValueError('Existing R10 trolley has an unexpected body hierarchy')
        return
    world = root.find('worldbody')
    if world is None:
        raise ValueError('R10 cart requires a MuJoCo worldbody')
    asset = root.find('asset')
    if asset is None:
        asset = ET.SubElement(root, 'asset')
    for name, (rgba, metallic, roughness) in _MATERIALS.items():
        ET.SubElement(asset, 'material', name='hb_r10_cart_' + name,
                      rgba=_text(rgba), specular=str(.7 if metallic else .15),
                      shininess=str(1. - roughness))
    yaw = math.radians(float(config.get('yaw_deg', 0.)))
    frame = ET.SubElement(world, 'body', name=BODY,
                          pos=_text(config.get('position', [0., 0., 0.])),
                          quat=_text(_axis_quaternion((0., 0., 1.), yaw)))
    ET.SubElement(frame, 'freejoint', name=FREE_JOINT)
    ET.SubElement(frame, 'inertial', pos='.01 0 .40', mass='7.4', diaginertia='.65 .83 .48')
    _frame(frame)
    _basket(frame)
    _wheels(frame)


def apply_usd(engine):
    """Mirror every cart visual and articulated wheel from MuJoCo primitives."""
    config = _configuration(engine.env.task)
    if config is None:
        return
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
    import mujoco
    stage, model = engine.stage, engine.env.model
    previous = getattr(engine, 'r10_shopping_cart_profile', None)
    if previous is not None:
        if previous != PROFILE:
            raise ValueError('Recreate the render mirror before changing the R10 cart')
        return
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        materials = {}
        for name, (rgba, metallic, roughness) in _MATERIALS.items():
            path = '/World/_materials/hb_r10_cart_' + name
            material = UsdShade.Material.Define(stage, path)
            shader = UsdShade.Shader.Define(stage, path + '/Surface')
            shader.CreateIdAttr('UsdPreviewSurface')
            shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgba[:3]))
            shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(metallic)
            shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(roughness)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
            materials['hb_r10_cart_' + name] = material
        mapped = {body for body, _, _ in engine.entries}
        for body_name in BODY_NAMES:
            bid = model.body(body_name).id
            if bid in mapped:
                raise ValueError(f'R10 cart body was already mapped before asset creation: {body_name}')
            path = '/World/Bodies/' + body_name
            assembly = UsdGeom.Xform.Define(stage, path)
            operation = assembly.MakeMatrixXform()
            # Leave the default unauthored here. engine.sync writes the live
            # value using the caller's edit target, which may be the root or
            # session layer; a stronger session identity would mask root edits.
            for gid in range(model.ngeom):
                if int(model.geom_bodyid[gid]) != bid or int(model.geom_group[gid]) != 1:
                    continue
                name = model.geom(gid).name
                size = model.geom_size[gid]
                shape_path = path + '/' + name
                kind = model.geom_type[gid]
                scale = None
                if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                    shape = UsdGeom.Cylinder.Define(stage, shape_path)
                    shape.CreateRadiusAttr(float(size[0]))
                    shape.CreateHeightAttr(float(2 * size[1]))
                    shape.CreateAxisAttr('Z')
                elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                    shape = UsdGeom.Cube.Define(stage, shape_path)
                    shape.CreateSizeAttr(2.)
                    scale = size
                else:
                    raise ValueError(f'Unsupported R10 cart visual primitive: {name}: {kind}')
                quaternion = model.geom_quat[gid]
                transform = Gf.Matrix4d().SetRotate(Gf.Quatd(
                    float(quaternion[0]), Gf.Vec3d(*map(float, quaternion[1:]))))
                transform.SetTranslateOnly(Gf.Vec3d(*map(float, model.geom_pos[gid])))
                if scale is not None:
                    transform = Gf.Matrix4d().SetScale(Gf.Vec3d(*map(float, scale))) * transform
                UsdGeom.Xformable(shape).MakeMatrixXform().Set(transform)
                material_name = model.material(int(model.geom_matid[gid])).name
                UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(materials[material_name])
            engine.entries.append((bid, operation, Gf.Matrix4d(1.)))
            mapped.add(bid)
    engine.r10_shopping_cart_profile = PROFILE
    engine.sync()


def add_catalog_entry(env):
    """Register the task-only free trolley without changing the source catalog."""
    if _configuration(env.task) is None:
        return
    if env.model.body(BODY).id < 0 or env.model.site(PUSH_HANDLE_SITE).id < 0:
        raise ValueError('Compile the R10 shopping-cart asset before registering it')
    entry = dict(id=BODY, body=BODY, mass_kg=8.8, grasp_site=PUSH_HANDLE_SITE,
                 handle_site=PUSH_HANDLE_SITE, asset='shopping_cart')
    movable = env.catalog.setdefault('movable', [])
    matches = [index for index, item in enumerate(movable) if item.get('id') == BODY]
    if len(matches) > 1:
        raise ValueError('Duplicate task-only R10 cart catalog entries')
    if matches:
        movable[matches[0]] = entry
    else:
        movable.append(entry)
