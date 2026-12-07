import bpy
from pathlib import Path
R=Path(__file__).resolve().parents[2];p=R/'source/blender_master/reference_apartment.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
if s.get('hb_h04_flat_soles'):raise SystemExit('Already authored')
r=next(o for o in s.objects if o.get('task_instance')=='H_doll_bed');mat=next(o for o in r.children_recursive if o.name=='H_doll_bed_foot').data.materials[0]
for sign in [-1,1]:
 bpy.ops.mesh.primitive_cube_add(size=1);o=bpy.context.object;o.name='H04 flat plush sole';o.parent=r;o.location=(sign*.04025,-.006,.002875);o.scale=(.052,.056,.004);o.data.materials.append(mat)
 bevel=o.modifiers.new('Rounded sole stitching','BEVEL');bevel.width=.12;bevel.segments=3
r.location.z+=.010;s['hb_h04_mattress_support_adjustment_m']=.010
s['hb_h04_flat_soles']=True;bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(p))
