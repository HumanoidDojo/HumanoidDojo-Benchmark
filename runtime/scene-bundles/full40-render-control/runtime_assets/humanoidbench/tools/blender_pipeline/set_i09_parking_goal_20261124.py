"""Author I09's user-confirmed parking destination from the recorded episode."""
import json
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'source/blender_master/factory.blend'
request = json.loads((ROOT / 'artifacts/i09_parking_goal_20261124'
                     / 'requested_parking_goal.json').read_text())
bpy.ops.wm.open_mainfile(filepath=str(SOURCE), load_ui=False, use_scripts=False)
bpy.context.preferences.filepaths.save_version = 0
scene = bpy.context.scene
goals = json.loads(scene['hb_task40_goals'])
goal = goals['I09']['push']['F05']
assert goal['position_xy'] == request['old_goal_xy'], goal
goal['position_xy'] = request['position_xy']
# The explicit world-space destination is the right-side parking position;
# remove the obsolete left workbench association from scripted navigation.
goal.pop('destination', None)
scene['hb_task40_goals'] = json.dumps(goals)
scene['hb_i09_parking_goal_20261124'] = json.dumps({
    'label': '右侧零件桌旁停车位',
    'position_xy_m': request['position_xy'],
    'reference_episode': request['reference_episode'],
    'reference_sim_time': request['reference_sim_time'],
    'reference_frame': 'F05 collision bounds center in world coordinates',
})
bpy.ops.wm.save_as_mainfile(filepath=str(SOURCE))
print('SET_I09_PARKING_GOAL', request['position_xy'], flush=True)
