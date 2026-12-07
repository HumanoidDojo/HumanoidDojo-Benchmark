"""Align task starts with the current bed doll and manually relocated cart."""
import bpy,json,math
from pathlib import Path
R=Path(__file__).resolve().parents[2]
bpy.context.preferences.filepaths.save_version=0
for scene,task,xy,yaw,side in [
 ('reference_apartment','H04',[7.65,9.0],0.,'right bedroom bed aisle, facing bed doll'),
 ('factory','I08',[2.4346263,4.08],math.pi/2,'behind current F06 cart handle, facing cart'),
]:
 path=R/'source/blender_master'/f'{scene}.blend'
 bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False,use_scripts=False)
 s=bpy.context.scene;sp=json.loads(s['hb_task40_robot_spawns'])
 sp[task]={'xy':xy,'yaw':yaw,'operation_side':side,'validated':True,'validation_scope':'initial and 1s WBC standing contact check; not task execution'}
 s['hb_task40_robot_spawns']=json.dumps(sp)
 bpy.ops.wm.save_as_mainfile(filepath=str(path))
 print(scene,task,sp[task],flush=True)
