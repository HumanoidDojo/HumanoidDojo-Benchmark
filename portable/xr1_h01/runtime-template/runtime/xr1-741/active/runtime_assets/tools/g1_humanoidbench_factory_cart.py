"""Task-specific structure and steering for the pallet-side F06 cart.

The original chassis, casters, handle, seven-kilogram chassis inertia and
body/joint IDs are retained. New surfaces share one body-local box definition
between MuJoCo contact/visual geometry and the render-only USD session layer.
"""
import copy
import xml.etree.ElementTree as ET

import numpy as np


PROFILE = 'pallet_cart_two_tiers_v1'
STEERING_PROFILE = 'fixed_local_x_v1'
BODY = 'F06'
UPPER_TOP = .68
# Half extents, in metres. Match F06's 1.20 x 0.80 m base and the .68 m
# upper surface of the existing F05 two-tier cart.
BOXES = [
    ('deck', (0., 0., .666), (.6, .4, .014), 'blue'),
    ('rim_left', (0., -.4, .684), (.6, .009, .014), 'blue'),
    ('rim_right', (0., .4, .684), (.6, .009, .014), 'blue'),
    ('rim_front', (-.6, 0., .684), (.009, .4, .014), 'blue'),
    ('rim_back', (.6, 0., .684), (.009, .4, .014), 'blue'),
] + [
    (f'post_{i}', (x, y, .436), (.018, .018, .216), 'steel')
    for i, (x, y) in enumerate(((-.5, -.32), (-.5, .32), (.5, -.32), (.5, .32)))
]


def configure_task(scene, task):
    if scene != 'factory':
        return
    task['cart_structure_overrides'] = {BODY: PROFILE}
    if task['id'] == 'I09':
        task['scoring_condition_version'] = 'i09-hand-push-current-load-arrival-no-speed-no-dwell-v4-20261124'
        task['terminal_description'] = (
            '三个指定零件在筐内且已松手，允许零件叠放、不要求各自直接接触筐底；'
            '筐由双层小车上层实际承重且已松手，允许边缘伸出上层区域；'
            '允许手或手腕接触小车任意部位推行，无需命中特定把手；'
            '小车中心进入指定目标点20厘米范围即完成并冻结；'
            '小车、筐和零件均无速度、角速度或保持时间要求。')
        task['failure_description'] = (
            '零件缺失、筐不在上层或小车未进入目标区域不算完成；'
            '机器人跌倒及违规碰撞等按通用失败规则判定。')
        task['scoring_phase_descriptions'] = {
            **{
                f'I09-{i:02d}': {
                    'completion': '指定零件位于筐内并已松手，允许叠放，不要求直接接触筐底。',
                    'failure': '指定零件不在筐内或未松手。',
                } for i in range(1, 4)
            },
            'I09-04': {
                'name': '筐放在小车上层',
                'completion': '装有三个指定零件的筐由小车上层实际承重且已松手；允许边缘伸出上层区域，无速度或保持时间要求。',
                'failure': '筐未由上层承重、未松手或缺少指定零件。',
            },
            'I09-05': {
                'name': '装载小车进入目标区域',
                'completion': '保持三个零件在筐内、筐在上层，将小车中心推入目标点20厘米范围，无需保持停留。',
                'failure': '小车未进入目标区域、筐滑落或缺少指定零件。',
            },
            'I09-06': {
                'name': '到达目标即完成',
                'completion': '装载正确的小车中心进入目标点20厘米范围即完成，无车速、角速度或停车等待要求。',
                'failure': '小车未进入目标区域、筐不在上层或缺少指定零件。',
            },
        }
    if task['id'] == 'I10' and task.get('pallet_placement'):
        # I10 now carries a carton directly from the conveyor to its empty
        # pallet slot. The cart remains scene furniture, without a push goal.
        task.pop('cart_steering_overrides', None)
        return
    if task['id'] == 'I10':
        # F06 is shared with I08, which still requires freely steering casters.
        # Keep all authored IDs and qpos dimensions and lock only this task.
        task['cart_steering_overrides'] = {BODY: STEERING_PROFILE}
        # Explicitly select the upper platform, independent of the generic
        # region selector's preferred world height. Preserve the push goal.
        task.setdefault('goals', {}).setdefault('placement', {})[BODY] = {
            'local_min': [-.45, -.27, UPPER_TOP],
            'local_max': [.45, .27, UPPER_TOP + .6],
        }
        # The conveyor body includes a high lamp/control assembly. Its whole
        # collision AABB is not the roller surface used for unloading.
        task['goals']['placement']['F03'] = {
            'local_min': [-1.54, -.44, .75],
            'local_max': [1.542, .44, 1.35],
            'support_geoms': [f'factory_c{i}' for i in range(151, 173)],
        }


def _enabled(task):
    overrides = (task or {}).get('cart_structure_overrides', {})
    if not overrides:
        return False
    if overrides != {BODY: PROFILE}:
        raise ValueError(f'Unsupported factory cart structure: {overrides}')
    return True


def _apply_steering_mujoco(root, task):
    overrides = (task or {}).get('cart_steering_overrides', {})
    if not overrides:
        return
    if overrides != {BODY: STEERING_PROFILE} or task.get('id') != 'I10':
        raise ValueError(f'Unsupported factory cart steering: {overrides}')
    equality = root.find('equality')
    if equality is None:
        equality = ET.SubElement(root, 'equality')
    for index in range(4):
        joint_name = f'{BODY}_wheel_{index}_swivel_joint'
        joint = root.find(f'.//body/joint[@name="{joint_name}"]')
        if joint is None or joint.get('type') != 'hinge' or joint.get('axis') != '0 0 1':
            raise ValueError(f'Missing original F06 steering hinge: {joint_name}')
        name = f'hb_I10_{BODY}_wheel_{index}_fixed_steering'
        existing = equality.find(f'joint[@name="{name}"]')
        attributes = dict(name=name, joint1=joint_name, polycoef='0 0 0 0 0',
                          active='true', solref='.002 1', solimp='.999 .999 .001')
        if existing is None:
            ET.SubElement(equality, 'joint', **attributes)
        elif existing.attrib != attributes:
            raise ValueError(f'Conflicting I10 steering constraint: {name}')


def apply_mujoco(root, task):
    # Apply even when the structural tier was already added by an earlier
    # model build. Camera recompilation must retain the passive constraints.
    _apply_steering_mujoco(root, task)
    if not _enabled(task):
        return
    body = root.find(f'.//body[@name="{BODY}"]')
    if body is None:
        raise ValueError('Missing pallet-side F06 cart')
    base = body.find('geom[@name="factory_c246"]')
    if (base is None or base.get('type') != 'box'
            or not np.allclose(np.fromstring(base.get('size', ''), sep=' '), [.6, .4, .0175], atol=1e-6)
            or not np.allclose(np.fromstring(base.get('pos', ''), sep=' '), [0., 0., .2025], atol=1e-6)):
        raise ValueError('F06 chassis changed; review the two-tier cart dimensions')
    if body.find('geom[@name="hb_F06_upper_deck_contact"]') is not None:
        return
    active = BODY not in task.get('visual_only_bodies', [])
    for name, pos, size, material in BOXES:
        collision = copy.deepcopy(base)
        collision.set('name', f'hb_F06_upper_{name}_contact')
        collision.set('pos', ' '.join(map(str, pos)))
        collision.set('size', ' '.join(map(str, size)))
        collision.set('quat', '1 0 0 0')
        collision.set('contype', '1' if active else '0')
        collision.set('conaffinity', '1' if active else '0')
        body.append(collision)
        ET.SubElement(body, 'geom', name=f'hb_F06_upper_{name}_visual', type='box',
                      pos=' '.join(map(str, pos)), size=' '.join(map(str, size)),
                      mass='0', contype='0', conaffinity='0', group='1',
                      material='factory_' + material)


def apply_usd(engine):
    if not _enabled(engine.env.task):
        return
    from pxr import Gf, Usd, UsdGeom, UsdShade
    stage = engine.stage
    parent = '/World/Bodies/' + BODY
    if not stage.GetPrimAtPath(parent):
        raise ValueError('Missing F06 render body')
    # Body roots have an export offset. Cancel it for newly authored shapes,
    # whose coordinates already belong to the MuJoCo body frame.
    bid = engine.env.model.body(BODY).id
    offset = next(offset for body, _, offset in engine.entries if body == bid)
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        assembly = UsdGeom.Xform.Define(stage, parent + '/BenchmarkUpperTier')
        assembly.MakeMatrixXform().Set(offset.GetInverse())
        for name, pos, size, material in BOXES:
            shape = UsdGeom.Cube.Define(stage, str(assembly.GetPath()) + '/' + name)
            shape.CreateSizeAttr(2.)
            transform = Gf.Matrix4d().SetScale(Gf.Vec3d(*size))
            transform.SetTranslateOnly(Gf.Vec3d(*pos))
            shape.MakeMatrixXform().Set(transform)
            binding = UsdShade.Material.Get(stage, '/World/_materials/' + material)
            if not binding:
                raise ValueError(f'Missing original factory material: {material}')
            UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(binding)
