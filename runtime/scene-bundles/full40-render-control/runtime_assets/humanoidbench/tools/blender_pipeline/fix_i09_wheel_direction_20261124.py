"""Lock F05 caster steering toward I09's destination, retaining free axles."""
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'source/blender_master/factory.blend'
bpy.ops.wm.open_mainfile(filepath=str(SOURCE), load_ui=False, use_scripts=False)
bpy.context.preferences.filepaths.save_version = 0
scene = bpy.context.scene
assert not scene.get('hb_i09_fixed_wheels_20261124'), 'F05 wheels already locked'
objects = {o.get('task_instance', o.name): o for o in scene.objects if o.get('sim_body')}
cart = objects['F05']
goal = json.loads(scene['hb_task40_goals'])['I09']['push']['F05']['position_xy']
world_delta = Vector((goal[0] - cart.matrix_world.translation.x,
                      goal[1] - cart.matrix_world.translation.y, 0))
local_delta = cart.matrix_world.to_quaternion().inverted() @ world_delta
angle = math.atan2(local_delta.y, local_delta.x)
source_xml = ET.parse(ROOT / 'scenes/factory/scene.xml')
changes = []
for index in range(4):
    name = f'F05_wheel_{index}_swivel'
    swivel = objects[name]
    body = source_xml.find(f'.//body[@name="{name}"]')
    inertia = body.find('inertial')
    assert swivel.get('sim_joint') == 'hinge' and float(inertia.get('mass')) == .08
    # The shared exporter supports a seed with no joints as an authored fixed
    # body. Preserve its physical mass distribution instead of its fallback
    # inertia for static scene roots.
    swivel['hb_seed'] = json.dumps({
        'joints': [], 'mass': float(inertia.get('mass')),
        'ipos': list(map(float, inertia.get('pos').split())),
        'iquat': list(map(float, inertia.get('quat', '1 0 0 0').split())),
        'inertia': list(map(float, inertia.get('diaginertia').split())),
        'sites': [{'name': s.get('name'), 'pos': list(map(float, s.get('pos').split()))}
                  for s in body.findall('site')],
        'collisions': [],
    })
    assert not body.findall('geom[@group="2"]'), 'Review caster collision seed'
    del swivel['sim_joint']
    swivel.rotation_mode = 'QUATERNION'
    swivel.rotation_quaternion = (math.cos(angle / 2), 0, 0, math.sin(angle / 2))
    # The original fixed hub/race/fork proxies surround each swivel. Turn
    # these together with the bearing and tire, around the same pivot.
    pivot = swivel.location.copy()
    turn = (cart.matrix_world @ Matrix.Translation(pivot)
            @ Matrix.Rotation(angle, 4, 'Z') @ Matrix.Translation(-pivot)
            @ cart.matrix_world.inverted())
    for base in ('Axle hub', 'Caster fork', 'Swivel race'):
        part_name = base if index == 0 else f'{base}.{index:03d}'
        part = bpy.data.objects[part_name]
        assert part.parent == cart, part_name
        part.matrix_world = turn @ part.matrix_world
    changes.append(name)
scene['hb_i09_fixed_wheels_20261124'] = json.dumps({
    'cart': 'F05', 'goal_xy_m': goal, 'local_heading_rad': angle,
    'world_heading_rad': math.atan2(world_delta.y, world_delta.x),
    'fixed_steering_bodies': changes, 'free_rolling_axles': 4,
    'upper_deck_m': .58,
})
bpy.context.view_layer.update()
bpy.ops.wm.save_as_mainfile(filepath=str(SOURCE))
print('FIXED_I09_WHEEL_DIRECTION', math.degrees(angle), changes, flush=True)
