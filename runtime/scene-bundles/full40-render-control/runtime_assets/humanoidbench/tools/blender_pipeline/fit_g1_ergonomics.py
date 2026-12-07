"""Fit authored furniture and grip geometry to measured G1 reach (Blender authority)."""
import bpy,json,math
from pathlib import Path
from mathutils import Vector
R=Path(__file__).resolve().parents[2]
def owner(o):
 while o and not o.get('sim_body'):o=o.parent
 return o
for key in ['factory','retail']:
 p=R/'source/blender_master'/f'{key}.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
 if s.get('hb_g1_ergonomics'):continue
 O={o.get('task_instance',o.name):o for o in s.objects if o.get('sim_body')};resets=json.loads(s.get('hb_task40_resets','{}'))
 def deform(ob,fn):
  # Apply in owner coordinates, preserving child transforms and material UVs.
  root=owner(ob);M=root.matrix_world.inverted()@ob.matrix_world;inv=M.inverted();ob.data=ob.data.copy()
  for v in ob.data.vertices:v.co=inv@Vector(fn(M@v.co))
  ob.data.update()
 def desk(n,old,new):
  for c in O[n].children_recursive:
   if c.type=='MESH':deform(c,lambda v:(v.x,v.y,v.z*new/old if v.z<old else v.z+new-old))
 def lower_props(names,delta):
  for n in names:O[n].location.z+=delta
  for task,poses in resets.items():
   for n,pose in poses.items():
    if n in names and pose['position'][2]>.6:pose['position'][2]+=delta
 def grip_site(root,mesh):
  pts=[root.matrix_world.inverted()@mesh.matrix_world@Vector(v) for v in mesh.bound_box];root['grasp']=tuple(sum((v for v in pts),Vector())/len(pts))
 if key=='factory':
  desk('F01',.805,.74);lower_props(['F12','F13','F14','F15'],-.065)
  for n in ['F05','F06']:
   root=O[n]
   for c in root.children_recursive:
    if c.type!='MESH' or owner(c)!=root:continue
    if 'Push handle grip' in c.name:
     # Keep the horizontal span, reduce the round section from 52 to 28 mm.
     cx=.47 if n=='F05' else .57
     deform(c,lambda v:(cx+(v.x-cx)*28/52,v.y,.86+(v.z-.96)*28/52))
     bpy.context.view_layer.update();grip_site(root,c)
    elif 'Push handle upright' in c.name:deform(c,lambda v:(v.x,v.y,.2+(v.z-.2)*(.66/.76)))
    elif n=='F05':deform(c,lambda v:(v.x,v.y,v.z if v.z<=.2 else .2+(v.z-.2)*.8))
   root['hb_g1_handle_height']=.86
  door=O['F07_hinge']
  for c in door.children:
   if c.type=='MESH' and c.name.startswith('Door pull'):
    deform(c,lambda v:(v.x,v.y,v.z-.14));bpy.context.view_layer.update();grip_site(door,c)
  sp=json.loads(s.get('hb_task40_robot_spawns','{}'));sp['I08'].update(xy=[3.50,4.80],yaw=math.pi,operation_side='cart handle side');s['hb_task40_robot_spawns']=json.dumps(sp)
 elif key=='retail':
  desk('R01',.9,.76);desk('R02',.85,.74);lower_props(['R08','R09','R10'],-.11)
  for n in ['R08','R13']:
   root=O[n]
   for c in root.children:
    if c.type!='MESH':continue
    if 'Basket top grip' in c.name:
     deform(c,lambda v:(v.x,v.y,v.z-.10));bpy.context.view_layer.update();grip_site(root,c)
    elif 'Hinged handle arm' in c.name:deform(c,lambda v:(v.x,v.y,.253+(v.z-.253)*(.065/.165)))
  door=O['R06_hinge']
  for c in door.children:
   if c.type=='MESH' and 'Vertical pull' in c.name:
    deform(c,lambda v:(v.x,v.y,.89+(v.z-.955)*(.32/.57)));bpy.context.view_layer.update();grip_site(door,c)
 s['hb_task40_resets']=json.dumps(resets);s['hb_g1_ergonomics']='20261026: 0.74m work surfaces; 0.86m cart grips; 28mm grip diameter; 0.68m upper deck'
 bpy.ops.wm.save_as_mainfile(filepath=str(p));print('G1 FIT',key)
