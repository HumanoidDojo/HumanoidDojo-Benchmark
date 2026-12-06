"""Give the pallet-side F06 cart a second load-bearing tier in both engines.

The original chassis, casters, handle, seven-kilogram chassis inertia and
body/joint IDs are retained. New surfaces share one body-local box definition
between MuJoCo contact/visual geometry and the render-only USD session layer.
"""
import copy
import xml.etree.ElementTree as ET

import numpy as np


PROFILE = 'pallet_cart_two_tiers_v1'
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
    if task['id'] == 'I10':
        # Explicitly select the upper platform, independent of the generic
        # region selector's preferred world height. Preserve the push goal.
        task.setdefault('goals', {}).setdefault('placement', {})[BODY] = {
            'local_min': [-.45, -.27, UPPER_TOP],
            'local_max': [.45, .27, UPPER_TOP + .6],
        }


def _enabled(task):
    overrides = (task or {}).get('cart_structure_overrides', {})
    if not overrides:
        return False
    if overrides != {BODY: PROFILE}:
        raise ValueError(f'Unsupported factory cart structure: {overrides}')
    return True


def apply_mujoco(root, task):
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
