"""Lower F05's upper tray by 10 cm in the saved Blender authority."""
import json
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'source/blender_master/factory.blend'
bpy.ops.wm.open_mainfile(filepath=str(SOURCE), load_ui=False, use_scripts=False)
scene = bpy.context.scene
if scene.get('hb_i09_upper_tier_20261124'):
    raise SystemExit('F05 upper tier has already been lowered')
root = next(o for o in scene.objects
            if o.get('sim_body') and o.get('task_instance', o.name) == 'F05')
tray_names = {'Powder coated platform.001', *(
    f'Tray folded lip.{i:03d}' for i in range(4, 8))}
post_names = {'Upright post', *(f'Upright post.{i:03d}' for i in range(1, 4))}
changed = []
for child in root.children_recursive:
    if child.name not in tray_names | post_names:
        continue
    assert child.type == 'MESH'
    transform = root.matrix_world.inverted() @ child.matrix_world
    inverse = transform.inverted()
    points = [transform @ v.co for v in child.data.vertices]
    low, high = min(p.z for p in points), max(p.z for p in points)
    if child.name in tray_names:
        assert .65 < low < .68 and .679 < high < .7, (child.name, low, high)
    else:
        assert abs(low - .2) < 1e-5 and abs(high - .68) < 1e-5
    child.data = child.data.copy()
    for vertex, point in zip(child.data.vertices, points):
        point.z = (point.z - .1 if child.name in tray_names
                   else .2 + (point.z - .2) * (.38 / .48))
        vertex.co = inverse @ Vector(point)
    child.data.update()
    changed.append(child.name)
assert set(changed) == tray_names | post_names, changed
scene['hb_i09_upper_tier_20261124'] = json.dumps({
    'body': 'F05', 'upper_surface_before_m': .68,
    'upper_surface_after_m': .58, 'delta_m': -.1,
    'lower_surface_m': .2, 'changed_objects': sorted(changed)})
bpy.ops.wm.save_as_mainfile(filepath=str(SOURCE))
print('LOWERED_I09_UPPER_TIER', sorted(changed), flush=True)
