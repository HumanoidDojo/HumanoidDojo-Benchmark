import bpy,math
from pathlib import Path
from mathutils import Vector
R=Path(__file__).resolve().parents[2]
bpy.ops.wm.open_mainfile(filepath=str(R/'source/blender_master/reference_apartment.blend'),load_ui=False,use_scripts=False)
s=bpy.context.scene;root=next(o for o in s.objects if o.get('task_instance')=='H_doll_floor');keep=set(root.children_recursive)|{root}
for o in s.objects:o.hide_render=o not in keep or bool(o.get('hb_collision_only'))
target=root.matrix_world@Vector((.01,0,.085))
bpy.ops.mesh.primitive_plane_add(size=200,location=(target.x,target.y,.280))
f=bpy.context.object;m=bpy.data.materials.new('Studio warm gray');m.diffuse_color=(.19,.22,.24,1);f.data.materials.append(m)
bpy.ops.object.camera_add(location=target+Vector((-.61,-.45,.30)));cam=bpy.context.object;cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=52;s.camera=cam
for delta,power,size in [((-.4,-.3,.65),35,.6),((.2,.4,.5),22,.5)]:
 bpy.ops.object.light_add(type='AREA',location=target+Vector(delta));o=bpy.context.object;o.data.energy=power;o.data.shape='DISK';o.data.size=size;o.rotation_euler=(target-o.location).to_track_quat('-Z','Y').to_euler()
s.world=bpy.data.worlds.new('Puppy Studio');s.world.use_nodes=True;s.world.node_tree.nodes['Background'].inputs[0].default_value=(.35,.35,.35,1);s.world.node_tree.nodes['Background'].inputs[1].default_value=.35
s.render.engine='CYCLES';s.cycles.samples=48;s.cycles.use_denoising=True;s.render.resolution_x=1200;s.render.resolution_y=900;s.render.resolution_percentage=100
s.view_settings.view_transform='AgX';s.render.filepath=str(R/'artifacts/prone_puppy/blender_sculpt.png');bpy.ops.render.render(write_still=True)
