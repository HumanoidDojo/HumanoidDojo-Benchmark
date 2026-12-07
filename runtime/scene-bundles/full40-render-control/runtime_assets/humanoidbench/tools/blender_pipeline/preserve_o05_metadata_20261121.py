"""Preserve the reviewed O05 goal and broad-side spawn during scene expansion.

These two reviewed generated metadata records predated their persistence in
Blender. Import them into the editable authority so every future export keeps
exactly the established O05 task, alongside O11.
"""
from pathlib import Path
import argparse
import json
import bpy

R=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--backup-authoring',type=Path,default=R.parent/'humanoidbench_backups/task_expansion_20261121_before/scenes/office/task40_authoring.json')
a=p.parse_args()
reviewed=json.loads(a.backup_authoring.read_text())
source=R/'source/blender_master/office.blend'
bpy.ops.wm.open_mainfile(filepath=str(source),load_ui=False,use_scripts=False)
s=bpy.context.scene
for field,property_name in [('goals','hb_task40_goals'),('robot_spawns','hb_task40_robot_spawns')]:
    current=json.loads(s.get(property_name,'{}'))
    current['O05']=reviewed[field]['O05']
    s[property_name]=json.dumps(current,ensure_ascii=False)
s['hb_o05_metadata_preserved_20261121']='Reviewed pre-expansion goal and north-aisle broad-side spawn persisted from original scene metadata; all geometry unchanged.'
bpy.ops.wm.save_as_mainfile(filepath=str(source))
print('O05_REVIEWED_METADATA_PRESERVED',a.backup_authoring)
