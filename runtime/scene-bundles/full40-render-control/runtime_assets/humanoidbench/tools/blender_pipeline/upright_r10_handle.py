"""Keep the taller folding handle upright in R10, preserving staggered products."""
import bpy,json,shutil
from pathlib import Path
R=Path(__file__).resolve().parents[2];p=R/'source/blender_master/retail.blend';b=R/'source/history/r10_upright_handle/retail.blend';b.parent.mkdir(parents=True,exist_ok=True)
if not b.exists():shutil.copy2(p,b)
bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene;j=json.loads(s.get('hb_task40_joint_resets','{}'));j.setdefault('R10',{})['R07_folding_handle_joint']=0.;s['hb_task40_joint_resets']=json.dumps(j);s['hb_r10_handle_pose']='upright, staggered products retained';bpy.ops.wm.save_as_mainfile(filepath=str(p))
