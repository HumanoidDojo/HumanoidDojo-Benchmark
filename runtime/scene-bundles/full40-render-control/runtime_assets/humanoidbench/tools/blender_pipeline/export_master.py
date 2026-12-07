"""Export one saved Blender authority to MJCF, USD, and shared physics metadata."""
import bpy,sys,json,math,re,hashlib,xml.etree.ElementTree as E
from pathlib import Path
from mathutils import Vector,Matrix
R=Path(__file__).resolve().parents[2];V=R;KEY=sys.argv[1]
sys.path.insert(0,str(R/'tools/blender_pipeline'))
from task_metadata_compat import remap_task_metadata
source=R/'source/blender_master'/f'{KEY}.blend'
bpy.ops.wm.open_mainfile(filepath=str(source),load_ui=False,use_scripts=False);scene=bpy.context.scene
layout={'room_m':list(scene['hb_size'])};bake_manifest=json.loads((R/'textures_baked'/KEY/'manifest.json').read_text())['materials'];looks=json.loads((R/'isaac_assets/source_looks.json').read_text())[KEY]
exec((R/'tools/blender_pipeline/export_mjcf.py').read_text(),globals())
contact=E.SubElement(rt,'contact')
for a,b in json.loads(scene.get('hb_contact_exclusions','[]')):E.SubElement(contact,'exclude',body1=a,body2=b)
couplings=json.loads(scene.get('hb_equalities','[]'))
if couplings:
 eq=E.SubElement(rt,'equality')
 for item in couplings:E.SubElement(eq,'joint',**item)
E.indent(rt);E.ElementTree(rt).write(R/'scenes'/KEY/'scene.xml',encoding='utf-8',xml_declaration=True)
# Metadata is derived from the same saved Blender body transforms and generated XML.
metadata=[]
for name,ob in bodyobs.items():
 b=bodies[name];mat=rigid(ob);par=owner(ob.parent)
 metadata.append({'id':b.get('name'),'blender_object':ob.name,'world_matrix':[list(row) for row in mat],'parent':bodies[par.name].get('name') if par else None,'joints':[dict(j.attrib) for j in b.findall('joint')],'inertial':dict(b.find('inertial').attrib) if b.find('inertial') is not None else None,'collisions':[dict(g.attrib) for g in b.findall('geom') if g.get('group')=='2']})
assert len({b['id'] for b in metadata})==len(metadata), 'Duplicate Blender task_instance body IDs'
folder=R/'isaac_assets'/KEY;folder.mkdir(exist_ok=True)
meta={'scene':KEY,'source_blend':str(source.relative_to(R)),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'size':layout['room_m'],'bodies':metadata,'collision_meshes':collision_mesh_data,'catalog':catalog,'changes':json.loads(scene['hb_changes']),'contact_exclusions':json.loads(scene.get('hb_contact_exclusions','[]')),'joint_couplings':couplings}
(folder/'authoring_manifest.json').write_text(json.dumps(meta,indent=2))
# Use Blender's actual tessellation in every renderer. A Boolean opening may
# leave a concave n-gon that RTX otherwise fan-splits across the empty cavity.
bpy.ops.wm.usd_export(filepath=str(folder/'authored.usdc'),export_animation=False,export_materials=True,export_textures=True,overwrite_textures=True,relative_paths=True,generate_preview_surface=True,export_lights=False,export_cameras=False,export_curves=False,export_hair=False,export_armatures=False,root_prim_path='/World',evaluation_mode='RENDER',visible_objects_only=True,export_custom_properties=True,author_blender_name=True,triangulate_meshes=True)
taskmeta={'scene':KEY,'source_blend':str(source.relative_to(R)),'source_sha256':meta['source_sha256'],'bindings':json.loads(scene.get('hb_task40_bindings','{}')),'resets':json.loads(scene.get('hb_task40_resets','{}')),'joint_resets':json.loads(scene.get('hb_task40_joint_resets','{}')),'robot_spawns':json.loads(scene.get('hb_task40_robot_spawns','{}')),'layout_overrides':json.loads(scene.get('hb_layout_overrides','{}')),'goals':json.loads(scene.get('hb_task40_goals','{}')),'layout_revision':scene.get('hb_layout_revision','')}
taskmeta=remap_task_metadata(taskmeta,json.loads((R/'tasks/catalog40.json').read_text()))
(R/'scenes'/KEY/'task40_authoring.json').write_text(json.dumps(taskmeta,indent=2))
print('EXPORTED_FROM_BLENDER',KEY,len(metadata),'bodies',flush=True)

volume_path=R/'scenes'/KEY/'deformable.json'
if scene.get('hb_volume_plush'):volume_path.write_text(scene['hb_volume_plush'])
elif volume_path.exists():volume_path.unlink()
