"""Read the current Blender plush as the source for volumetric soft-body authoring."""
import bpy,json
from pathlib import Path
from mathutils import Vector
R=Path(__file__).resolve().parents[2];bpy.ops.wm.open_mainfile(filepath=str(R/'source/blender_master/reference_apartment.blend'),load_ui=False,use_scripts=False)
root=next(o for o in bpy.context.scene.objects if o.get('task_instance')=='H_doll_floor');bpy.context.view_layer.update();inv=root.matrix_world.inverted();parts=[];deps=bpy.context.evaluated_depsgraph_get()
for ob in root.children_recursive:
 if ob.type!='MESH':continue
 obj=ob.evaluated_get(deps);me=obj.to_mesh();me.calc_loop_triangles();T=inv@ob.matrix_world
 v=[list(T@x.co) for x in me.vertices];faces=[list(t.vertices) for t in me.loop_triangles];ma=ob.data.materials[0] if ob.data.materials else None
 rgba=list(ma.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value) if ma else [.5,.3,.15,1]
 parts.append({'name':ob.name,'vertices':v,'faces':faces,'rgba':rgba});print(ob.name,len(v),flush=True);obj.to_mesh_clear()
out=R/'asset_library/deformable_plush/surface.json';out.write_text(json.dumps({'body':'H_doll_floor','mass':float(root.get('hb_plush_total_mass',.04802)),'parts':parts}));print(out)
