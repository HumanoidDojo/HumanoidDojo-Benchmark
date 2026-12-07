"""Author compliant plush assemblies in Blender; preserve scale, pose and total mass."""
import bpy,json,shutil,itertools
from pathlib import Path
from mathutils import Matrix,Vector
R=Path(__file__).resolve().parents[2]
for key in ('reference_apartment'):
 p=R/'source/blender_master'/f'{key}.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
 if s.get('hb_compliant_plush_v1'):continue
 backup=R/'source/history/compliant_plush_v1'/p.name;backup.parent.mkdir(parents=True,exist_ok=True)
 if not backup.exists():shutil.copy2(p,backup)
 exclusions=json.loads(s.get('hb_contact_exclusions','[]'));report=[]
 for name in ('H_doll_bed','H_doll_floor','H_doll_large','H_doll_small'):
  root=next(o for o in s.objects if o.get('task_instance')==name);meshes=[o for o in root.children_recursive if o.type=='MESH'];total=float(root['mass']);bpy.context.view_layer.update()
  # Recover dimensions in the doll's own coordinates (H04 lies on the bed).
  pts=[root.matrix_world.inverted()@o.matrix_world@Vector(v) for o in meshes for v in o.bound_box];scale=(max(p.z for p in pts)-min(p.z for p in pts))/.295
  groups={'head':[o for o in meshes if any(t in o.name.lower() for t in ('head','ear','eye'))]}
  for side,sign in [('left',-1),('right',1)]:
   for part in ('arm','foot'):
    groups[part+'_'+side]=[o for o in meshes if (part in o.name.lower() or (part=='foot' and 'sole' in o.name.lower())) and (root.matrix_world.inverted()@o.matrix_world.translation).x*sign>0]
  assert len({o.name for v in groups.values() for o in v})==sum(len(v) for v in groups.values())
  root['mass']=total*.52;root['hb_plush_total_mass']=total
  parts=[root]
  for label,objects in groups.items():
   assert objects,(name,label)
   if label=='head':pivot=(0,0,.165*scale);fraction=.2;k=.18*scale**2;limit=30
   elif label.startswith('arm'):pivot=((-.06 if 'left' in label else .06)*scale,0,.16*scale);fraction=.07;k=.07*scale**2;limit=45
   else:pivot=((-.046 if 'left' in label else .046)*scale,0,.055*scale);fraction=.07;k=1.2*scale**2;limit=18
   ob=bpy.data.objects.new(name+'_soft_'+label,None);s.collection.objects.link(ob);ob.parent=root;ob.matrix_basis=Matrix.Translation(Vector(pivot));bpy.context.view_layer.update()
   for mesh in objects:
    world=mesh.matrix_world.copy();mesh.parent=ob;mesh.matrix_world=world
   ob['sim_body']=True;ob['task_instance']=ob.name;ob['hb_body_id']=ob.name;ob['sim_joint']='ball';ob['mass']=total*fraction;ob['range']=(0,limit);ob['stiffness']=k;ob['damping']=.012*scale**2 if label.startswith(('head','arm')) else .055*scale**2;ob['frictionloss']=.0001;ob['hb_internal_joint']=True;ob['hb_task40_created']=True;parts.append(ob)
  for part in parts:
   part['hb_friction']=(1.1,.01,.001);part['hb_contact_priority']=1;part['hb_solref']=(.015,1);part['hb_solimp']=(.9,.99,.002)
  # Plush pieces overlap at sewn seams; exclude internal contacts only.
  for a,b in itertools.combinations(parts,2):exclusions.append([a['task_instance'],b['task_instance']])
  report.append({'id':name,'mass_kg':total,'segments':len(parts),'linear_scale':scale,'friction':[1.1,.01,.001]})
 s['hb_contact_exclusions']=json.dumps(exclusions);s['hb_compliant_plush_v1']=json.dumps(report);bpy.ops.wm.save_as_mainfile(filepath=str(p));print(key,report,flush=True)
