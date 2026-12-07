import bpy,json
from pathlib import Path
R=Path(__file__).resolve().parents[2];V=R/'outputs/g1_dex3_indoor'
bpy.ops.wm.open_mainfile(filepath=str(V/'models/factory.blend'));poses=json.loads((V/'scenes/factory/settled_initial_poses.json').read_text())['poses']
if 'F11__carton' not in bpy.data.objects:
 source=bpy.data.objects['F08__carton'];mapping={o:o.copy() for o in [source]+list(source.children_recursive)}
 for old,new in mapping.items():bpy.context.scene.collection.objects.link(new);new.parent=mapping.get(old.parent)
 new=mapping[source];new.name='F11__carton';new['task_instance']='F11';new.location=(3.4,2.2,.001)
for o in bpy.context.scene.objects:
 key=o.get('task_instance',o.name)
 if o.type=='EMPTY' and key in poses:
  v=poses[key];o.location=v[:3];o.rotation_mode='QUATERNION';o.rotation_quaternion=v[3:]
bpy.context.view_layer.update();bpy.ops.wm.save_as_mainfile(filepath=str(V/'models/factory.blend'))
bpy.ops.export_scene.gltf(filepath=str(V/'models/factory.glb'),export_format='GLB',export_apply=True,export_extras=True,export_cameras=False,export_lights=False)
bpy.ops.wm.obj_export(filepath=str(V/'models/obj/factory/scene.obj'),export_materials=True,export_uv=True,export_normals=True,export_triangulated_mesh=True,forward_axis='Y',up_axis='Z',path_mode='COPY',apply_modifiers=True)
