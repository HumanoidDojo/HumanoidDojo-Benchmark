import bpy,sys,math,json,re,hashlib,xml.etree.ElementTree as E
from pathlib import Path
from mathutils import Vector,Matrix
R=Path(__file__).resolve().parents[2];V=R/'outputs/g1_dex3_indoor';KEY='factory'
src=(R/'work/v2/build_real.py').read_text(encoding='utf8').split("exec((Path(__file__).parent/'fast_geometry.py')")[0];exec(src,globals())
bpy.ops.wm.open_mainfile(filepath=str(V/'models/factory.blend'));scene=bpy.context.scene;M={m.name:m for m in bpy.data.materials};GROUP=None
exec((R/'work/v2/fast_geometry.py').read_text(encoding='utf8'),globals())
code=(R/'work/v3/build_commercial.py').read_text(encoding='utf8');exec(code[code.index('def remove_children'):code.index('\nroots=')],globals())
for root in [o for o in scene.objects if o.type=='EMPTY' and o.name.startswith('F30_bin_')]:lightbin(root,.34,.28,.12)
GROUP=None;bpy.context.view_layer.update();layout=json.loads((V/'scenes/factory/layout.json').read_text(encoding='utf8'));layout['parts_row']['bin_dimensions_m']=[.34,.28,.12]
exec((R/'work/v3/export_blender.py').read_text(encoding='utf8'),globals())
(V/'scenes/factory/layout.json').write_text(json.dumps(layout,ensure_ascii=False,indent=2),encoding='utf8')
bpy.ops.wm.save_as_mainfile(filepath=str(V/'models/factory.blend'))
