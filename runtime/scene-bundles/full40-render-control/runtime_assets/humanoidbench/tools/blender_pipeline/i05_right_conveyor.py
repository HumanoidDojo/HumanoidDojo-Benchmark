"""Move I05 pickup toward the right rack; preserve its reserved second-tier bay."""
import bpy,json
from pathlib import Path
R=Path(__file__).resolve().parents[2];p=R/'source/blender_master/factory.blend'
bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);bpy.context.preferences.filepaths.save_version=0;s=bpy.context.scene
ob=next(o for o in s.objects if o.get('task_instance')=='F10');ob.location.x=6.5
res=json.loads(s['hb_task40_resets']);res['I05']['F10']['position'][0]=6.5;s['hb_task40_resets']=json.dumps(res)
sp=json.loads(s['hb_task40_robot_spawns']);sp['I05']['xy']=[6.5,6.05];sp['I05']['operation_side']='right conveyor pickup side, facing carton';sp['I05'].pop('validated',None);s['hb_task40_robot_spawns']=json.dumps(sp)
bpy.ops.wm.save_as_mainfile(filepath=str(p))
