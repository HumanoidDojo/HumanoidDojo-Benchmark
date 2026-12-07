"""Persist audited operation-side spawn poses in the authoritative Blender files."""
import bpy,json,sys
from pathlib import Path
R=Path(__file__).resolve().parents[2];allsp=json.loads((R/'artifacts/task40_layout_revision/spawns.json').read_text())
for key,sp in allsp.items():
 assert all(v['validated'] for v in sp.values()),key
 p=R/'source/blender_master'/f'{key}.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False)
 bpy.context.scene['hb_task40_robot_spawns']=json.dumps(sp);bpy.ops.wm.save_as_mainfile(filepath=str(p))
