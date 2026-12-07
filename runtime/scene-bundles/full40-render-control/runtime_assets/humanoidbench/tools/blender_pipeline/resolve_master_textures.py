"""Resolve delivered texture paths and pack them into the Blender authority."""
import bpy,sys
from pathlib import Path
R=Path(__file__).resolve().parents[2];key=sys.argv[1];path=R/'source/blender_master'/f'{key}.blend'
bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False,use_scripts=False)
index={p.name:p for root in [R/'models/textures',R/'source/original_blender'] for p in root.rglob('*') if p.is_file() and p.suffix.lower() in ['.png','.jpg','.jpeg','.hdr','.exr']}
folder=R/'source/blender_master/textures'/key;folder.mkdir(parents=True,exist_ok=True)
for im in bpy.data.images:
 if im.source!='FILE':continue
 src=Path(bpy.path.abspath(im.filepath))
 if not src.exists() and src.name in index:im.filepath=str(index[src.name]);im.reload()
 if not im.packed_file and not Path(bpy.path.abspath(im.filepath)).exists():raise RuntimeError(f'Missing source image: {im.name} {im.filepath}')
 if Path(im.filepath).suffix.lower() in ['.hdr','.exr']:im.pack();continue
 _=im.pixels[0];im.filepath_raw=str(folder/(Path(im.name).stem+'.png'));im.file_format='PNG';im.save();im.pack()
bpy.ops.wm.save_as_mainfile(filepath=str(path));print('PACKED',key)
