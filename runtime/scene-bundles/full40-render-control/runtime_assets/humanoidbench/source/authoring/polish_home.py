import bpy,bmesh
from pathlib import Path
R=Path(__file__).resolve().parents[2];V=R/'outputs/g1_dex3_indoor'
for key in ['reference_apartment','three_bedroom_v10']:
 bpy.ops.wm.open_mainfile(filepath=str(V/'models'/f'{key}.blend'))
 for m in bpy.data.materials:
  if '_details_' not in m.name or m.get('color_linearized') or not m.use_nodes:continue
  bs=m.node_tree.nodes.get('Principled BSDF');col=list(bs.inputs['Base Color'].default_value)
  bs.inputs['Base Color'].default_value=tuple([c/12.92 if c<=.04045 else ((c+.055)/1.055)**2.4 for c in col[:3]]+[col[3]])
  if any(s in m.name for s in ['steel','aluminum']):bs.inputs['Metallic'].default_value=.85;bs.inputs['Roughness'].default_value=.25
  if 'rubber' in m.name:bs.inputs['Roughness'].default_value=.85
  m['color_linearized']=True
 seen=set()
 for ob in bpy.context.scene.objects:
  if ob.type!='MESH' or '_details_' not in ob.name or ob.data.name in seen:continue
  seen.add(ob.data.name);me=ob.data;bm=bmesh.new();bm.from_mesh(me);bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=.000001);bm.to_mesh(me);bm.free()
  for poly in me.polygons:poly.use_smooth=True
  me.set_sharp_from_angle(angle=1.3)
 bpy.ops.wm.save_as_mainfile(filepath=str(V/'models'/f'{key}.blend'))
 print('POLISHED',key,flush=True)
