"""Restore the shared R02/R06 basket station to its previous wall-side position."""
import bpy
from pathlib import Path
R=Path(__file__).resolve().parents[2];p=R/'source/blender_master/retail.blend'
bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False)
s=bpy.context.scene;objects={o.get('task_instance'):o for o in s.objects if o.get('sim_body')}
objects['R13'].location=(.62,6.65,.7499995)
objects['R14'].location=(.62,6.65,0)
s['hb_r02_r06_wall_basket']='Shared R13 on R14 at original wall-side station; shallow basket and low handle retained.'
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(p))
