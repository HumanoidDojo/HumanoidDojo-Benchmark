"""Keep F05 wheels fixed, with rolling perpendicular to its push handle."""
import json
from pathlib import Path

import bpy
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'source/blender_master/factory.blend'
REFERENCE = (ROOT / 'artifacts/i09_fixed_wheels_20261124/before'
             / 'source/blender_master/factory.blend')
names = [f'F05_wheel_{i}_swivel' for i in range(4)] + [
    base if i == 0 else f'{base}.{i:03d}'
    for base in ('Axle hub', 'Caster fork', 'Swivel race') for i in range(4)]
bpy.ops.wm.open_mainfile(filepath=str(REFERENCE), load_ui=False, use_scripts=False)
matrices = {name: [list(row) for row in bpy.data.objects[name].matrix_basis]
            for name in names}
bpy.ops.wm.open_mainfile(filepath=str(SOURCE), load_ui=False, use_scripts=False)
bpy.context.preferences.filepaths.save_version = 0
scene = bpy.context.scene
for name in names:
    obj = bpy.data.objects[name]
    if name.startswith('F05_wheel_'):
        assert not obj.get('sim_joint') and not json.loads(obj['hb_seed'])['joints']
    obj.matrix_basis = Matrix(matrices[name])
scene['hb_i09_fixed_wheels_20261124'] = json.dumps({
    'cart': 'F05', 'direction_reference': 'perpendicular to push handle',
    'local_forward_axis': [-1, 0, 0], 'local_handle_axis': [0, 1, 0],
    'local_steering_heading_rad': 0, 'fixed_steering_bodies': names[:4],
    'free_rolling_axles': 4, 'upper_deck_m': .58,
})
bpy.context.view_layer.update()
bpy.ops.wm.save_as_mainfile(filepath=str(SOURCE))
print('ALIGNED_I09_WHEELS_PERPENDICULAR_TO_HANDLE', flush=True)
