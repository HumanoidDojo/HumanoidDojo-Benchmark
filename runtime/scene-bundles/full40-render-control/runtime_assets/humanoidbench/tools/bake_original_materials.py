"""Bake original Blender shader colors and tangent-space normals on UV tiles.
No scene lighting or fixed cast shadows are baked into movable objects.
"""
import bpy, json, sys, hashlib, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from PIL import Image
R=Path(__file__).resolve().parents[1]
key=sys.argv[1]
p=R/'source/blender_master'/f'{key}.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False)
O=R/'textures_baked'/key;O.mkdir(parents=True,exist_ok=True)
materials={m.name:m for m in bpy.data.materials}
# Restrict to materials present in both the original .blend and current simulation.
xml=ET.parse(R/'scenes'/key/'scene.xml');mapping={}
for m in xml.findall('./asset/material'):
 name=m.get('name');source=name
 if name not in materials and name.startswith(key+'_'):source=name[len(key)+1:]
 if name=='hb_floor_muted':source='tile' if key=='retail' else 'concrete' if key=='factory' else 'floor_tile'
 if source in materials:mapping[name]=source
# Remove geometry only from this in-memory baking session; originals remain untouched.
for ob in list(bpy.data.objects):bpy.data.objects.remove(ob,do_unlink=True)
scene=bpy.context.scene;scene.render.engine='CYCLES';scene.cycles.device='CPU';scene.cycles.samples=8
scene.render.threads_mode='FIXED';scene.render.threads=6
scene.render.bake.margin=8;scene.render.bake.use_clear=True;scene.render.bake.use_selected_to_active=False
scene.view_settings.view_transform='Standard';scene.view_settings.look='Medium High Contrast' if False else 'None'
scene.view_settings.exposure=0;scene.view_settings.gamma=1
bpy.ops.mesh.primitive_plane_add(size=2);ob=bpy.context.object
results={};errors=[]
for source in sorted(set(mapping.values())):
 m=materials[source]
 if not m.use_nodes:continue
 n=m.node_tree.nodes;links=m.node_tree.links
 # Bake a full repeating UV tile; MuJoCo retains the original texrepeat.
 # Otherwise a quarter-tile baked from UV*.25 becomes a visible repeated stripe.
 for mapping_node in list(n):
  if mapping_node.type=='VECT_MATH' and mapping_node.operation=='MULTIPLY' and mapping_node.inputs[0].is_linked:
   upstream=mapping_node.inputs[0].links[0].from_socket
   if upstream.node.type=='TEX_COORD' and upstream.name=='UV':
    for connection in list(mapping_node.outputs[0].links):
     links.new(upstream, connection.to_socket)
 principled=next((x for x in n if x.type=='BSDF_PRINCIPLED'),None)
 if principled is None:continue
 transmission=float(principled.inputs['Transmission Weight'].default_value)
 if transmission>.1 or 'glass' in source.lower() or 'clear_material' in source.lower():
  results[source]={'skipped':'transparent material retained in MuJoCo'};continue
 out=next(x for x in n if x.type=='OUTPUT_MATERIAL')
 old_surface=[(x.from_socket,x.to_socket) for x in out.inputs['Surface'].links]
 ob.data.materials.clear();ob.data.materials.append(m)
 digest=hashlib.sha256(source.encode()).hexdigest()[:12]
 has_detail=bool(principled.inputs['Base Color'].is_linked or principled.inputs['Normal'].is_linked)
 resolution=1024 if has_detail else 16
 image=bpy.data.images.new('hb_bake_'+digest,width=resolution,height=resolution,alpha=False)
 image.colorspace_settings.name='sRGB'
 target=n.new('ShaderNodeTexImage');target.image=image;n.active=target;target.select=True
 emission=n.new('ShaderNodeEmission');base=principled.inputs['Base Color']
 if base.is_linked:links.new(base.links[0].from_socket,emission.inputs['Color'])
 else:emission.inputs['Color'].default_value=base.default_value
 links.new(emission.outputs[0],out.inputs['Surface'])
 try:
  bpy.ops.object.bake(type='EMIT')
  albedo=O/(digest+'_albedo.png');image.filepath_raw=str(albedo);image.file_format='PNG';image.save()
  for link in list(out.inputs['Surface'].links):links.remove(link)
  for a,b in old_surface:links.new(a,b)
  has_normal=principled.inputs['Normal'].is_linked
  normal_path=None
  if has_normal:
   normal=bpy.data.images.new('hb_normal_'+digest,width=resolution,height=resolution,alpha=False)
   normal.colorspace_settings.name='Non-Color';target.image=normal
   bpy.ops.object.bake(type='NORMAL',normal_space='TANGENT')
   normal_path=O/(digest+'_normal.png');normal.filepath_raw=str(normal_path);normal.file_format='PNG';normal.save()
  rgb=np.asarray(Image.open(albedo).convert('RGB'),dtype=float)/255
  # Preserve small-scale normal relief as a low-amplitude color approximation.
  # This is not a native normal map or world-space illumination in MuJoCo.
  if normal_path:
   normals=np.asarray(Image.open(normal_path).convert('RGB'),dtype=float)/127.5-1
   relief=np.clip(.94+.06*normals[:,:,2]+.09*normals[:,:,0]-.09*normals[:,:,1],.82,1.1)
   rgb=np.clip(rgb*relief[:,:,None],0,1)
  final=O/(digest+'_mujoco.png');Image.fromarray(np.round(rgb*255).astype('uint8')).save(final)
  results[source]={'albedo':str(albedo.relative_to(R)),'normal':str(normal_path.relative_to(R)) if normal_path else None,'texture':str(final.relative_to(R)), 'resolution':resolution,'roughness':float(principled.inputs['Roughness'].default_value),'roughness_map':principled.inputs['Roughness'].is_linked,'metallic':float(principled.inputs['Metallic'].default_value)}
  print('BAKED',key,source,resolution,flush=True)
 except Exception as exc:
  errors.append({'material':source,'error':str(exc)});print('FAILED',source,exc,flush=True)
 finally:
  for link in list(out.inputs['Surface'].links):links.remove(link)
  for a,b in old_surface:links.new(a,b)
  n.remove(target);n.remove(emission)
report={'scene':key,'blend':str(p.relative_to(R)),'blend_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'method':'Cycles EMIT albedo and tangent NORMAL on UV tiles; subtle normal-to-color relief; no world shadow bake','mapping':mapping,'materials':results,'errors':errors}
(O/'manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
assert not errors,errors
