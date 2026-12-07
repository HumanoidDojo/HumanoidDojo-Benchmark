"""Remap factory I11--I13 to left-side new types 04--06; touch no assets."""
from pathlib import Path
import copy
import json
import bpy

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'source/blender_master/factory.blend'
OUT = ROOT / 'artifacts/task_expansion_20261121/factory'
MAP = {'I14': 'I11', 'I15': 'I12', 'I16': 'I13'}
RETIRED = {f'I{n:02d}' for n in range(11, 17)}
FIELDS = ['hb_task40_resets', 'hb_task40_goals', 'hb_task40_robot_spawns',
          'hb_layout_overrides', 'hb_task40_joint_resets']
bpy.ops.wm.open_mainfile(filepath=str(SOURCE), load_ui=False, use_scripts=False)
scene = bpy.context.scene
if scene.get('hb_factory_left_tasks_20261121'):
    raise SystemExit('Factory left-side task metadata already remapped')
before = {name: json.loads(scene.get(name, '{}')) for name in FIELDS}
assert set(before['hb_task40_resets']['I14']) == {f'F31_part_4_{n}' for n in range(3)}
assert set(before['hb_task40_resets']['I15']) == {f'F31_part_5_{n}' for n in range(3)}
assert set(before['hb_task40_resets']['I16']) == {f'F31_part_6_{n}' for n in range(3)}
for name, old in before.items():
    new = {key: copy.deepcopy(value) for key, value in old.items() if key not in RETIRED}
    for source, target in MAP.items():
        if source in old:
            new[target] = copy.deepcopy(old[source])
    for key, value in old.items():
        if key not in RETIRED:
            assert new[key] == value
    scene[name] = json.dumps(new)

stations = json.loads(scene['hb_factory_six_part_types'])
for row in stations:
    row['task'] = f"I{row['type']+7:02d}" if row['type'] >= 4 else None
scene['hb_factory_six_part_types'] = json.dumps(stations)
scene['hb_factory_sort_task_mapping'] = json.dumps({'I11': 4, 'I12': 5, 'I13': 6})
scene['hb_factory_left_tasks_20261121'] = True
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(SOURCE))

report_path = OUT / 'authoring.json'
report = json.loads(report_path.read_text())
report['stations'] = stations
report['tasks'] = [row for row in stations if row['task'] is not None]
report['task_mapping'] = {'I11': 4, 'I12': 5, 'I13': 6}
report['task_metadata_revision'] = 'I11--I13 are only the three left-side new part types; I14--I16 retired'
report_path.write_text(json.dumps(report, indent=2))
(OUT / 'task_metadata_remap.json').write_text(json.dumps({
    'scope': 'Metadata only; all six physical source/target bins and all 18 parts retained',
    'previous_to_current_task_ids': MAP,
    'removed_task_keys': ['I14', 'I15', 'I16'],
    'fields': FIELDS,
    'original_I01_I10_entries_unchanged': True,
    'mapping': report['tasks'],
}, indent=2))
print('FACTORY_LEFT_TASKS_REMAPPED', json.dumps(report['task_mapping']), flush=True)
