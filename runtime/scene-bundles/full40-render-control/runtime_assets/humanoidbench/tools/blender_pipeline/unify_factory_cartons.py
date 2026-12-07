"""Author one medium carton specification for all factory stock and tasks."""
import bpy,json,shutil,math
from pathlib import Path
from mathutils import Matrix,Vector
R=Path(__file__).resolve().parents[2];p=R/'source/blender_master/factory.blend';backup=R/'source/history/medium_cartons_20261029/factory.blend';backup.parent.mkdir(parents=True,exist_ok=True)
if not backup.exists():shutil.copy2(p,backup)
bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
if s.get('hb_medium_cartons_v1'):raise SystemExit('Already authored')
roots=[o for o in s.objects if o.get('sim_body') and o.get('asset_id') in ['carton','handleless_carton']];template=next(o for o in roots if o.get('task_instance')=='F09');parts=[]
for c in template.children_recursive:
 if c.type=='MESH':parts.append((c.name,c.data.copy(),template.matrix_world.inverted()@c.matrix_world,[(m.type,m.width,m.segments) for m in c.modifiers if m.type=='BEVEL']))
records=[];res=json.loads(s.get('hb_task40_resets','{}'))
for o in roots:
 n=o.get('task_instance',o.name);pts=[o.matrix_world.inverted()@c.matrix_world@Vector(v) for c in o.children_recursive if c.type=='MESH' for v in c.bound_box];width=max(v.x for v in pts)-min(v.x for v in pts)
 for c in list(o.children_recursive):bpy.data.objects.remove(c,do_unlink=True)
 for name,mesh,mat,mods in parts:
  data=mesh.copy();transform=Matrix.Diagonal(Vector((1.25,1.25,1.30,1)))@mat
  for v in data.vertices:v.co=transform@v.co
  obj=bpy.data.objects.new('Medium carton '+name,data);s.collection.objects.link(obj);obj.parent=o
  for typ,w,segments in mods:
   m=obj.modifiers.new('Carton edge radius',typ);m.width=w;m.segments=segments
 # Narrow stock bays have 36.6 cm pitch. Turn the common box rather than rescale it.
 if n.startswith('STOCK_') and width<.4:
  o.rotation_mode='QUATERNION';from mathutils import Quaternion
  o.rotation_quaternion=o.rotation_quaternion@Quaternion((0,0,1),math.pi/2)
  for reset in res.values():
   if n in reset:reset[n]['quaternion']=list(o.rotation_quaternion)
 o['grasp']=(0,0,.13);o['mass']=1.0;o['hb_friction']=(.9,.008,.0003);o['handleless']=True;o['carton_size_m']=(.4,.3,.26)
 if 'hb_seed' in o:del o['hb_seed']
 records.append({'id':n,'size_m':[.4,.3,.26],'mass_kg':1.0,'position':list(o.location),'rotated_for_narrow_bay':n.startswith('STOCK_') and width<.4})
s['hb_task40_resets']=json.dumps(res);s['hb_medium_cartons_v1']=True;bpy.ops.wm.save_as_mainfile(filepath=str(p))
a=R/'asset_library/factory_medium_cartons';a.mkdir(exist_ok=True);objects=set(roots)
for o in roots:objects.update(o.children_recursive)
bpy.data.libraries.write(str(a/'cartons.blend'),objects,path_remap='ABSOLUTE',fake_user=True);(a/'index.json').write_text(json.dumps({'source':'source/blender_master/factory.blend','nominal_dimensions':'shell dimensions, excluding thin sealing tape and barcode','boxes':records},indent=2));print('UNIFIED',len(records),'cartons')
