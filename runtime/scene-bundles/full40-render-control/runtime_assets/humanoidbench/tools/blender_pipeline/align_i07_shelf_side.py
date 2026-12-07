"""Place I07 G1 on the pallet side nearest the shelf, facing the cartons."""
import bpy,json,math
from pathlib import Path
R=Path(__file__).resolve().parents[2];p=R/'source/blender_master/factory.blend'
bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);bpy.context.preferences.filepaths.save_version=0
s=bpy.context.scene;sp=json.loads(s['hb_task40_robot_spawns']);sp['I07']={'xy':[.632,6.32],'yaw':-math.pi/2,'operation_side':'pallet shelf-facing side, facing cartons','validated':True,'validation_scope':'1s WBC contact check, not manipulation execution'};s['hb_task40_robot_spawns']=json.dumps(sp)
bpy.ops.wm.save_as_mainfile(filepath=str(p))
