"""Store renderer light conversion in Blender, preserving source Cycles lighting."""
import bpy,json
from pathlib import Path
R=Path(__file__).resolve().parents[2]
for key in ['reference_apartment']:
 p=R/'source/blender_master'/f'{key}.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False)
 s=bpy.context.scene
 s['hb_render_calibration']=json.dumps({'mujoco':{'ambient':.5,'headlight':.28,'key':.22,'specular':.08},'isaac':{'area_conversion':450,'sun_conversion':450,'environment_conversion':6000,'ocio_config':'source/blender_master/color_management/config.ocio'}})
 for n in s.world.node_tree.nodes:
  if n.type=='TEX_ENVIRONMENT' and n.image and n.image.packed_file:
   dest=R/'source/blender_master/textures'/key/'world_environment.hdr';dest.write_bytes(n.image.packed_file.data);n.image.filepath='//textures/'+key+'/world_environment.hdr'
 bpy.ops.wm.save_as_mainfile(filepath=str(p))
