import bpy,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
res={}
for p in (root/'source/original_blender').rglob('*.blend'):
 bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False)
 res[p.stem]={'file':str(p),'objects':len(bpy.data.objects),'materials':[{'name':m.name,'nodes':[(n.type,n.image.name if n.type=='TEX_IMAGE' and n.image else '') for n in m.node_tree.nodes] if m.use_nodes else []} for m in bpy.data.materials], 'images':[{'name':i.name,'packed':bool(i.packed_file),'path':i.filepath} for i in bpy.data.images]}
 print(p.stem,len(bpy.data.objects),[m.name for m in bpy.data.materials][:45],flush=True)
(root/'artifacts/blender_inspection.json').write_text(json.dumps(res,indent=2))
