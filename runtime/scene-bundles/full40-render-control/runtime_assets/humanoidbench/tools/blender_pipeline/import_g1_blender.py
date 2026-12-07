"""Editable visual reference for the reused G1/Dex3 rig; kinematics stay official."""
import bpy,json
from pathlib import Path
from mathutils import Matrix,Vector
R=Path(__file__).resolve().parents[2];p=R/'source/blender_master/robots';d=json.loads((p/'g1_dex3_import.json').read_text());bpy.ops.wm.read_factory_settings(use_empty=True)
for geo in d['geometry']:
 if geo['type']==7:
  mesh=bpy.data.meshes.new(geo['name']);mesh.from_pydata(geo['vertices'],[],geo['faces']);mesh.update();o=bpy.data.objects.new(geo['name'],mesh);bpy.context.scene.collection.objects.link(o)
 else:continue
 o.matrix_world=Matrix(geo['rotation']).to_4x4();o.matrix_world.translation=Vector(geo['position']);o['robot_body']=geo['body'];o['robot_source']='G1 EDU Dex3 reused model';m=bpy.data.materials.new(geo['name']+'_material');m.diffuse_color=geo['rgba'];o.data.materials.append(m)
bpy.context.scene['robot_actuators']=json.dumps(d['actuators']);bpy.context.scene['robot_joint_spec']=json.dumps(d['joints']);bpy.context.scene['robot_scope']='Visual import of existing G1/Dex3; official collision, dynamics and actuators are reused in MuJoCo, not regenerated from visual meshes.'
bpy.ops.wm.save_as_mainfile(filepath=str(p/'g1_dex3.blend'))
