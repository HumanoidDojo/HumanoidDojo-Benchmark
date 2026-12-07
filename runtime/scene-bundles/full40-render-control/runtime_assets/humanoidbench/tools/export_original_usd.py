"""Export original Blender scene geometry, PBR materials and packed textures to USD."""
import bpy,sys,json
from pathlib import Path
R=Path(__file__).resolve().parents[1];key=sys.argv[1]
p=next((R/'source/original_blender').rglob(key+('_v2.blend' if key in ['office','retail','factory'] else '.blend')))
bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False)
O=R/'isaac_assets'/key;O.mkdir(parents=True,exist_ok=True)
objects=[]
for ob in bpy.data.objects:
 if ob.type=='MESH':
  objects.append({'name':ob.name,'parent':ob.parent.name if ob.parent else None,'location':list(ob.matrix_world.translation),'materials':[m.name if m else None for m in ob.data.materials]})
# Original look, including normal/roughness maps supported by USD Preview Surface.
bpy.ops.wm.usd_export(filepath=str(O/'original.usdc'),export_animation=False,export_materials=True,export_textures=True,overwrite_textures=True,relative_paths=True,generate_preview_surface=True,export_lights=False,export_cameras=False,export_curves=False,export_hair=False,export_armatures=False,root_prim_path='/World',evaluation_mode='RENDER',visible_objects_only=True,export_custom_properties=True,author_blender_name=True)
(O/'source_objects.json').write_text(json.dumps(objects,ensure_ascii=False,indent=2))
print('EXPORTED',key,len(objects),flush=True)
