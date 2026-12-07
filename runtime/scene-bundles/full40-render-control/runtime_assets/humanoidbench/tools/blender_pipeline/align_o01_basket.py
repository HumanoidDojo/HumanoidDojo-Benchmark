"""O01 uses the same basket on the three-drawer pedestal as the default office."""
import bpy,json,shutil
from pathlib import Path
R=Path(__file__).resolve().parents[2];p=R/'source/blender_master/office.blend';backup=R/'source/history/o01_pedestal_basket/office.blend';backup.parent.mkdir(parents=True,exist_ok=True)
if not backup.exists():shutil.copy2(p,backup)
bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
res=json.loads(s.get('hb_task40_resets','{}'));res.get('O01',{}).pop('O08',None)
if not res.get('O01'):res.pop('O01',None)
s['hb_task40_resets']=json.dumps(res);s['hb_o01_basket_on_pedestal']=True
basket=next(o for o in s.objects if o.get('task_instance')=='O08');print('O01 basket default pose',list(basket.location))
bpy.ops.wm.save_as_mainfile(filepath=str(p))
