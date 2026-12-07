"""Render the saved Blender authority for comparison (no generated stand-in images)."""
import bpy,sys,math
from pathlib import Path
from mathutils import Vector
R=Path(__file__).resolve().parents[2];key=sys.argv[1];bpy.ops.wm.open_mainfile(filepath=str(R/'source/blender_master'/f'{key}.blend'),load_ui=False,use_scripts=False)
s=bpy.context.scene;x,y=s['hb_size'][:2];target=Vector((x/2,y/2,.4));eye=target+Vector((2,-max(x,y)*.55,max(x,y)*1.9));cam=s.camera;cam.data.type='PERSP';cam.data.lens=35;cam.data.sensor_width=36;cam.location=eye;cam.rotation_euler=(target-eye).to_track_quat('-Z','Y').to_euler()
for o in s.objects:
 if any(t in o.name.lower() for t in ['ceiling','roof beam']) and o.type!='LIGHT':o.hide_render=True
s.render.engine='CYCLES';s.cycles.samples=16;s.cycles.use_denoising=True;s.cycles.device='CPU';s.render.threads_mode='FIXED';s.render.threads=8;s.render.resolution_x=1200;s.render.resolution_y=900;s.render.resolution_percentage=100;s.render.image_settings.file_format='PNG';s.render.filepath=str(R/'artifacts/blender_alignment'/f'{key}_blender.png');bpy.ops.render.render(write_still=True)
