"""Add a low fabric support for H06 and remove the reference bedroom white stool."""
import bpy,json,shutil,math
from mathutils import Vector
from pathlib import Path
R=Path(__file__).resolve().parents[2]
for key in ('reference_apartment'):
 p=R/'source/blender_master'/f'{key}.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
 if s.get('hb_h06_ottoman_v1'):continue
 backup=R/'source/history/h06_ottoman_v1'/p.name;backup.parent.mkdir(parents=True,exist_ok=True)
 if not backup.exists():shutil.copy2(p,backup)
 objects={o.get('task_instance'):o for o in s.objects if o.get('sim_body')};removed=set()
 if key=='reference_apartment':
  old=objects['left_side_table'];removed.add('left_side_table')
  for c in list(old.children_recursive):bpy.data.objects.remove(c,do_unlink=True)
  bpy.data.objects.remove(old,do_unlink=True)
  bindings=json.loads(s['hb_task40_bindings']);bindings['bedside']='left_desk';s['hb_task40_bindings']=json.dumps(bindings)
 doll=objects['H_doll_floor'];x,y=doll.location[:2]
 if key=='three_bedroom_v10':y=6.92
 support=bpy.data.objects.new('H06_fabric_ottoman',None);s.collection.objects.link(support);support.location=(x,y,0)
 for k,v in {'sim_body':True,'task_instance':'H06_fabric_ottoman','hb_body_id':'H06_fabric_ottoman','asset_id':'low_fabric_ottoman','mass':5.,'hb_friction':(.9,.01,.001),'hb_task40_created':True}.items():support[k]=v
 fabric=bpy.data.materials.new('H06_warm_grey_fabric');fabric.use_nodes=True;bs=fabric.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(.34,.30,.25,1);bs.inputs['Roughness'].default_value=.95
 # Fine procedural weave for Blender/native USD, solid matching color in MuJoCo.
 nodes=fabric.node_tree.nodes;links=fabric.node_tree.links;noise=nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=190;bump=nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.12;bump.inputs['Distance'].default_value=.0007;links.new(noise.outputs['Fac'],bump.inputs['Height']);links.new(bump.outputs['Normal'],bs.inputs['Normal'])
 dark=bpy.data.materials.new('H06_recessed_base');dark.use_nodes=True;dark.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=(.055,.04,.028,1)
 def box(name,pos,size,mat,radius):
  bpy.ops.mesh.primitive_cube_add(size=1);o=bpy.context.object;o.name=name;o.parent=support;o.location=pos;o.dimensions=size;bpy.ops.object.transform_apply(location=False,rotation=False,scale=True);o.data.materials.append(mat);bevel=o.modifiers.new('Soft rounded edges','BEVEL');bevel.width=radius;bevel.segments=5;return o
 box('Ottoman recessed short plinth',(0,0,.018),(.40,.30,.036),dark,.008)
 box('Ottoman upholstered body',(0,0,.145),(.50,.40,.23),fabric,.025)
 box('Ottoman padded seat',(0,0,.255),(.50,.40,.05),fabric,.016)
 # Preserve plush compliance and seat both soles on the flat central top.
 doll.location.x=x;doll.location.y=y;doll.rotation_mode='QUATERNION';doll.rotation_quaternion=(0,0,0,1);bpy.context.view_layer.update()
 meshes=[c for c in doll.children_recursive if c.type=='MESH'];low=min((c.matrix_world@Vector(v)).z for c in meshes for v in c.bound_box);doll.location.z+=.28-low
 bpy.context.view_layer.update();pose={'position':list(doll.location),'quaternion':list(doll.rotation_quaternion)}
 for prop in ('hb_task40_resets','hb_layout_overrides'):
  data=json.loads(s.get(prop,'{}'))
  for entry in data.values():
   poses=entry.get('poses',{}) if prop=='hb_layout_overrides' else entry
   for n in removed:poses.pop(n,None)
   if 'H_doll_floor' in poses:poses['H_doll_floor']=pose.copy()
   if prop=='hb_layout_overrides':entry['deleted']=[n for n in entry.get('deleted',[]) if n not in removed]
  s[prop]=json.dumps(data)
 ex=json.loads(s.get('hb_contact_exclusions','[]'));s['hb_contact_exclusions']=json.dumps([pair for pair in ex if not removed.intersection(pair)])
 s['hb_h06_ottoman_v1']=json.dumps({'size_m':[.5,.4,.28],'doll_pose':pose,'removed':list(removed)});bpy.ops.wm.save_as_mainfile(filepath=str(p));print(key,s['hb_h06_ottoman_v1'],flush=True)
