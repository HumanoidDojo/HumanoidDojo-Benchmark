"""Author physical clearances and mechanical self-contact rules in the .blend."""
import bpy,json,sys
from pathlib import Path
from mathutils import Matrix,Vector
R=Path(__file__).resolve().parents[2];key=sys.argv[1];path=R/'source/blender_master'/f'{key}.blend';bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False,use_scripts=False)
s=bpy.context.scene
old=json.loads((R/'source/migration_baseline'/key/'interaction_catalog.json').read_text());roomdoors={x['id'] for x in old.get('openable',[]) if x.get('kind')=='room_door'}
for ob in list(s.objects):
 name=str(ob.get('task_instance',''));seed=json.loads(ob['hb_seed']) if ob.get('hb_seed') else None
 targeted=name in roomdoors or ('shower_door' in name) or name=='F07_hinge'
 if targeted and not ob.get('hb_clearance_revision'):
  affine=Matrix.Identity(4)
  if seed:
   panel=next((c for c in seed['collisions'] if c['type']=='box' and ('panel' in c['name'] or 'glass' in c['name'])),None)
   if panel is None:continue
   ax=0 if panel['size'][0]>panel['size'][1] else 1;length=panel['size'][ax]*2;affine[ax][ax]=(length-.016)/length;affine[ax][3]=panel['pos'][ax]*(1-affine[ax][ax])
   h=panel['size'][2]*2;affine[2][2]=(h-.010)/h;affine[2][3]=panel['pos'][2]*(1-affine[2][2])
   for c in seed['collisions']:
    c['pos']=list(affine@Vector(c['pos']))
    if c['type']=='box':c['size']=[c['size'][i]*affine[i][i] for i in range(3)]
   ob['hb_seed']=json.dumps(seed)
  else:affine[0][0]=.96;affine[0][3]=.022;affine[2][2]=.992;affine[2][3]=.008
  world=ob.matrix_world.copy()
  for child in ob.children_recursive:
   if child.type in ['MESH','FONT']:child.matrix_world=world@affine@world.inverted()@child.matrix_world
  ob['hb_clearance_revision']='side clearance 8mm, vertical clearance 5mm; factory 22mm'
# Mechanical adjacency is authored once and exported to both contact engines.
def owner(ob):
 while ob and not ob.get('sim_body'):ob=ob.parent
 return ob
def moving(ob):return bool(ob and (ob.get('sim_joint') or moving(owner(ob.parent))))
def ident(ob):
 import re
 return re.sub('[^A-Za-z0-9_]+','_',str(ob.get('task_instance',ob.name)))
pairs=set()
for ob in s.objects:
 if not ob.get('sim_body') or not moving(ob):continue
 anchor=owner(ob.parent)
 while anchor and moving(anchor):anchor=owner(anchor.parent)
 if not anchor or anchor.get('task_instance') in ['world','architecture_world']:continue
 family=[anchor];queue=[anchor]
 while queue:
  p=queue.pop()
  for child in p.children:
   if child.get('sim_body'):
    if not child.get('sim_joint'):family.append(child);queue.append(child)
   else:queue.append(child)
 for fixed in family:
  if fixed!=ob:pairs.add(tuple(sorted([ident(ob),ident(fixed)])))
s['hb_contact_exclusions']=json.dumps(sorted(pairs));bpy.context.view_layer.update();bpy.ops.wm.save_as_mainfile(filepath=str(path));print(key,'authored contact pairs',len(pairs))
