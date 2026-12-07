"""Keep I10 box loading, then push its cart to the conveyor approach bay."""
import bpy,json
from pathlib import Path
R=Path(__file__).resolve().parents[2];p=R/'source/blender_master/factory.blend'
bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);bpy.context.preferences.filepaths.save_version=0
s=bpy.context.scene;goals=json.loads(s.get('hb_task40_goals','{}'));goals.setdefault('I10',{})['push']={'F06':{'position_xy':[5.4,5.6],'destination':'F03'}};s['hb_task40_goals']=json.dumps(goals)
bpy.ops.wm.save_as_mainfile(filepath=str(p))
