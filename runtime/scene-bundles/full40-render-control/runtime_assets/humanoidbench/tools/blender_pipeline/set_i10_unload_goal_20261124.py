"""Set the I10 straight cart route's cargo-side conveyor unloading goal.

Only task-goal metadata changes. F06 remains the freely steering shared asset;
the I10 runtime overlay alone adds passive locks to its four swivel joints.
"""
import json
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'source/blender_master/factory.blend'
BACKUP = ROOT / 'artifacts/i10_fixed_wheels_20261124/before/source/blender_master/factory.blend'
assert BACKUP.is_file(), 'The original source must be backed up first'
bpy.ops.wm.open_mainfile(filepath=str(SOURCE), load_ui=False, use_scripts=False)
bpy.context.preferences.filepaths.save_version = 0
scene = bpy.context.scene
goals = json.loads(scene['hb_task40_goals'])
goals.setdefault('I10', {}).setdefault('push', {})['F06'] = {
    'position_xy': [2.4546263, 6.7],
    'destination': 'F03',
    'label': '货堆侧传送带旁直行卸货区',
}
scene['hb_task40_goals'] = json.dumps(goals)
bpy.ops.wm.save_as_mainfile(filepath=str(SOURCE))
print('SET_I10_UNLOAD_GOAL', json.dumps(goals['I10'], ensure_ascii=False), flush=True)
