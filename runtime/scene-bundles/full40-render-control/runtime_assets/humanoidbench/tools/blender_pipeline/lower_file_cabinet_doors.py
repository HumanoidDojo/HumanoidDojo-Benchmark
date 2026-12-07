"""O04: open upper file shelf above a single-cavity double-door cupboard."""
import bpy,json,shutil
from pathlib import Path
R=Path(__file__).resolve().parents[2];p=R/'source/blender_master/office.blend';backup=R/'source/history/o04_lower_double_doors/office.blend';backup.parent.mkdir(parents=True,exist_ok=True)
if not backup.exists():shutil.copy2(p,backup)
bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
if s.get('hb_o04_lower_double_doors'):raise SystemExit('Already authored')
o=next(o for o in s.objects if o.get('task_instance')=='O04')
for c in list(o.children):
 if (c.name.startswith('Adjustable steel shelf') and .1<c.location.z<.63) or (c.name.startswith('Shelf pin') and c.location.z<.63):bpy.data.objects.remove(c,do_unlink=True)
white=bpy.data.materials['white'];steel=bpy.data.materials['steel']
def box(parent,name,pos,dims,mat):
 bpy.ops.mesh.primitive_cube_add(size=1);c=bpy.context.object;c.name=name;c.parent=parent;c.location=pos
 for v in c.data.vertices:
  for i in range(3):v.co[i]*=dims[i]
 c.data.materials.append(mat);mod=c.modifiers.new('Soft manufactured edges','BEVEL');mod.width=.001;mod.segments=3
 return c
for side,sign in [('left',1),('right',-1)]:
 name='O04_lower_'+side;d=bpy.data.objects.new(name,None);s.collection.objects.link(d);d.parent=o;d.location=(-sign*.568,-.277,.34)
 for k,v in dict(sim_body=True,task_instance=name,hb_body_id=name,sim_joint='hinge',axis=[0,0,1],range=[-105,0] if sign==1 else [0,105],mass=2.2,damping=.35,frictionloss=.08,grasp=[sign*.49,-.047,.10],asset_id='lower_cupboard_door',hb_friction=[.9,.008,.0003]).items():d[k]=v
 box(d,'Lower cupboard '+side+' door',(sign*.281,0,0),(.562,.025,.59),white)
 for z in [.045,.155]:box(d,'Door handle mount',(sign*.49,-.027,z),(.014,.03,.014),steel)
 box(d,'Vertical pull handle',(sign*.49,-.045,.10),(.014,.014,.124),steel)
o['asset_id']='open_upper_files_lower_double_cupboard';s['hb_o04_lower_double_doors']=True
bpy.ops.wm.save_as_mainfile(filepath=str(p));print('Removed lower internal shelf; added 2 hinged lower doors; upper shelf unchanged')
