"""Save the physical tetrahedral cage and its Blender surface binding into the master."""
import bpy,json,itertools
from pathlib import Path
R=Path(__file__).resolve().parents[2];p=R/'source/blender_master/reference_apartment.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);bpy.context.preferences.filepaths.save_version=0;s=bpy.context.scene
spec=json.loads((R/'asset_library/deformable_plush/volume.json').read_text());s['hb_volume_plush']=json.dumps(spec)
root=next(o for o in s.objects if o.get('task_instance')=='H_doll_floor');old=bpy.data.objects.get('H_doll_floor_deform_cage')
if old:bpy.data.objects.remove(old,do_unlink=True)
edges=sorted({tuple(sorted((t[i],t[j]))) for t in spec['tetrahedra'] for i in range(4) for j in range(i)})
mesh=bpy.data.meshes.new('Cotton-like volume cage');mesh.from_pydata(spec['points'],edges,[]);ob=bpy.data.objects.new('H_doll_floor_deform_cage',mesh);s.collection.objects.link(ob);ob.parent=root;ob.display_type='WIRE';ob.hide_render=True;ob['hb_no_collision']=True;ob['hb_collision_only']=True
root['hb_deformation_model']='Compressible tetrahedral continuum with damped surface skin; not a measured cotton constitutive model'
bpy.ops.wm.save_as_mainfile(filepath=str(p))
