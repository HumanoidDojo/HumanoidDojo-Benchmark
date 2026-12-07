import bpy,sys
from pathlib import Path
R=Path(__file__).resolve().parents[2];V=R/'outputs/g1_dex3_indoor';args=sys.argv[sys.argv.index('--')+1:];key=args[0]
bpy.ops.wm.open_mainfile(filepath=str(V/'models'/f'{key}.blend'));s=bpy.context.scene
s.cycles.use_auto_tile=False;s.render.threads_mode='FIXED';s.render.threads=6
if 'preview' in args:s.render.resolution_percentage=33;s.cycles.samples=10;s.render.filepath=str(R/'work/v3'/f'{key}_preview.png')
else:s.render.resolution_percentage=100;s.cycles.samples=12;s.render.filepath=str(V/'renders'/f'{key}_4k.png')
bpy.ops.render.render(write_still=True)
