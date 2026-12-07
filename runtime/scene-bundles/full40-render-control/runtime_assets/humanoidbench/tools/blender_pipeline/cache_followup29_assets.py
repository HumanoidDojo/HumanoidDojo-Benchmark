import bpy,json,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[2];lib=R/'asset_library/task40/followup_20261029';lib.mkdir(exist_ok=True);files=[]
for sc in ['office','retail','factory','reference_apartment']:
 p=R/'source/blender_master'/f'{sc}.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False)
 props=set()
 for o in bpy.context.scene.objects:
  n=str(o.get('task_instance',''))
  include=(sc=='office' and (n.startswith(('O','WB_MARK')) or n=='S02')) or (sc=='retail' and o.get('asset_id') in ['beverage_bottle_500ml','product_box','shopping_basket']) or(sc=='factory' and n in ['F05','F06','F08','F11','S20']) or(sc in ['reference_apartment'] and (n.startswith('H_') or n=='washer'))
  if include:props.add(o);props.update(o.children_recursive)
 target=lib/f'{sc}_props.blend';bpy.data.libraries.write(str(target),props,path_remap='ABSOLUTE',fake_user=True);files.append(str(target.relative_to(R)))
p=R/'asset_library/task40/index.json';data=json.loads(p.read_text());data['previous_files']=data.get('previous_files',[]) if data.get('files')==files else data.get('files',[]);data['files']=files;data['revision']='2026-10-29';p.write_text(json.dumps(data,ensure_ascii=False,indent=2))
