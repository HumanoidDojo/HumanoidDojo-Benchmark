"""Read source Blender shader and light settings without executing embedded scripts."""
import bpy,json
from pathlib import Path
R=Path(__file__).resolve().parents[1];out={}
for key in ['office','retail','factory','reference_apartment']:
 p=R/'source/blender_master'/f'{key}.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False)
 sc=bpy.context.scene;d={'view':{'transform':sc.view_settings.view_transform,'look':sc.view_settings.look,'exposure':sc.view_settings.exposure},'lights':[], 'materials':{}}
 d['render_calibration']=json.loads(sc.get('hb_render_calibration','{}'))
 d['world']={}
 if sc.world and sc.world.use_nodes:
  bg=next((n for n in sc.world.node_tree.nodes if n.type=='BACKGROUND'),None)
  if bg:
   d['world']={'color':list(bg.inputs['Color'].default_value)[:3],'strength':bg.inputs['Strength'].default_value}
   if bg.inputs['Color'].is_linked:
    env=bg.inputs['Color'].links[0].from_node
    if env.type=='TEX_ENVIRONMENT' and env.image:d['world']['texture']=bpy.path.abspath(env.image.filepath)
 cam=sc.camera
 if cam:d['camera']={'matrix':[list(row) for row in cam.matrix_world],'type':cam.data.type,'lens':cam.data.lens,'sensor_width':cam.data.sensor_width,'ortho_scale':cam.data.ortho_scale,'aspect':sc.render.resolution_x*sc.render.pixel_aspect_x/(sc.render.resolution_y*sc.render.pixel_aspect_y)}
 for ob in sc.objects:
  if ob.type=='LIGHT':d['lights'].append({'name':ob.name,'type':ob.data.type,'energy':ob.data.energy,'color':list(ob.data.color),'matrix':[list(row) for row in ob.matrix_world],'size':getattr(ob.data,'size',None),'size_y':getattr(ob.data,'size_y',None),'angle':getattr(ob.data,'angle',None),'shape':getattr(ob.data,'shape',None)})
 for m in bpy.data.materials:
  if not m.use_nodes:continue
  bs=next((n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED'),None)
  if not bs:continue
  d['materials'][m.name]={k:{'value':list(bs.inputs[k].default_value) if k=='Base Color' else bs.inputs[k].default_value,'links':[(l.from_node.name,l.from_socket.name) for l in bs.inputs[k].links]} for k in ['Base Color','Roughness','Metallic','Transmission Weight','Coat Weight','Coat Roughness']}
  d['materials'][m.name]['uv_scales']=[list(n.inputs[1].default_value) for n in m.node_tree.nodes if n.type=='VECT_MATH' and n.operation=='MULTIPLY' and n.inputs[0].is_linked and n.inputs[0].links[0].from_node.type=='TEX_COORD']
  d['materials'][m.name]['nodes']=[{'name':n.name,'type':n.type,'image':n.image.filepath if n.type=='TEX_IMAGE' and n.image else None} for n in m.node_tree.nodes]
 out[key]=d
(R/'isaac_assets/source_looks.json').write_text(json.dumps(out,indent=2))
