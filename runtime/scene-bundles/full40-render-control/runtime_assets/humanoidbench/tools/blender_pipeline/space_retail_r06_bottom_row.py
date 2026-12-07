"""Double R06's adjacent carton edge gaps in the saved Blender master."""
from pathlib import Path
import hashlib
import json

import bpy

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts/retail_r06_bottom_spacing_20261118'
SOURCE = ROOT / 'source/blender_master/retail.blend'
plan = json.loads((OUT / 'change_plan.json').read_text())
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == plan['source_sha256'], 'Source changed since backup'
bpy.ops.wm.open_mainfile(filepath=str(SOURCE), load_ui=False, use_scripts=False)
scene = bpy.context.scene
roots = {ob.get('task_instance', ob.name): ob for ob in scene.objects if ob.get('sim_body')}
before = {name: [list(row) for row in ob.matrix_world] for name, ob in roots.items()}
changes = []
for name, x in plan['target_x_m'].items():
    ob = roots[name]
    assert ob.parent is None, (name, 'Expected world-space root')
    original = list(ob.location)
    ob.location.x = x
    changes.append({'object': name, 'before_position_m': original, 'after_position_m': list(ob.location)})
bpy.context.view_layer.update()
for name, ob in roots.items():
    expected = before[name]
    if name in plan['target_x_m']:
        expected = [row.copy() for row in expected]
        expected[0][3] = plan['target_x_m'][name]
    assert all(abs(ob.matrix_world[i][j] - expected[i][j]) < 1e-6 for i in range(4) for j in range(4)), name
scene['hb_r06_bottom_row_spacing'] = json.dumps({
    'version': '20261118', 'definition': 'Adjacent carton edge gaps doubled; R11 fixed',
    'changes': changes,
})
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(SOURCE))
(OUT / 'blender_changes.json').write_text(json.dumps({
    'source_sha256_before': plan['source_sha256'],
    'source_sha256_after': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
    'changes': changes, 'unrelated_body_transforms_unchanged': True,
    'r11_transform_unchanged': True,
}, ensure_ascii=False, indent=2) + '\n')
print('R06 bottom row spaced:', len(changes), 'root translations; R11 retained', flush=True)
