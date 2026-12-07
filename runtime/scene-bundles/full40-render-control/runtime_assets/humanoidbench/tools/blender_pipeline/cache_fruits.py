import bpy,json
from pathlib import Path
R=Path(__file__).resolve().parents[2];p=R/'source/blender_master/reference_apartment.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);props=set();records=[]
for o in bpy.context.scene.objects:
 if str(o.get('task_instance','')).startswith('H_fruit'):
  props.add(o);props.update(o.children_recursive);records.append({'id':o['task_instance'],'asset_id':o['asset_id'],'mass_kg':o['mass'],'friction':list(o['hb_friction'])})
bpy.data.libraries.write(str(R/'asset_library/fruits/fruits.blend'),props,path_remap='ABSOLUTE',fake_user=True)
(R/'asset_library/fruits/index.json').write_text(json.dumps({'authoring':'Blender','library':'asset_library/fruits/fruits.blend','texture_source':'apple, pear, lemon: ambientCG CC0 photogrammetry, 2K color/normal/roughness; orange, banana: refined procedural UV/PBR','provenance':'source/external/fruit_scans/provenance.json','assets':records},ensure_ascii=False,indent=2))
