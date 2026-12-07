"""Author the 40-task props, mechanisms and presets in editable Blender masters."""
import bpy,json,math,sys,shutil
from pathlib import Path
from mathutils import Vector,Matrix
R=Path(__file__).resolve().parents[2];key=sys.argv[1];p=R/'source/blender_master'/f'{key}.blend'
backup=R/'source/history/task40_before'/p.name
if not backup.exists():shutil.copy2(p,backup)
bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
# Only our own revision is replaceable; existing scene assets remain intact.
for ob in list(s.objects):
 if ob.get('hb_task40_created'):bpy.data.objects.remove(ob,do_unlink=True)
def tag(o):o['hb_task40_created']=True;return o
def root(name,pos,kind='free',mass=.15,parent=None):
 o=tag(bpy.data.objects.new(name,None));s.collection.objects.link(o);o.parent=parent;o.location=pos;o['sim_body']=True;o['hb_body_id']=name;o['task_instance']=name;o['asset_id']=name;o['mass']=mass
 if kind:o['sim_joint']=kind
 return o
def material(name,color,rough=.65):
 m=bpy.data.materials.get('TASK_'+name) or bpy.data.materials.new('TASK_'+name);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*color,1);b.inputs['Roughness'].default_value=rough;return m
mats={n:material(n,c,r) for n,c,r in [('kraft',(.48,.29,.13),.85),('cream',(.8,.75,.62),.8),('blue',(.08,.26,.45),.7),('red',(.6,.10,.05),.6),('green',(.12,.38,.26),.5),('white',(.82,.83,.8),.4),('metal',(.32,.35,.38),.25),('black',(.025,.03,.035),.6),('toy',(.55,.32,.18),.95),('ink',(.03,.08,.18),.8)]}
def shape(parent,name,dim,pos,mat='white',typ='box'):
 if typ=='box':bpy.ops.mesh.primitive_cube_add(size=1)
 elif typ=='sphere':bpy.ops.mesh.primitive_uv_sphere_add(segments=24,ring_count=12,radius=1)
 else:bpy.ops.mesh.primitive_cylinder_add(vertices=32,radius=1,depth=2)
 o=tag(bpy.context.object);o.name=parent.name+'_'+name;o.parent=parent;o.location=pos;o.scale=Vector(dim) if typ=='box' else Vector(dim)/2;o.data.materials.append(mats[mat]);o['hb_collision_type']='ellipsoid' if typ=='sphere' else 'cylinder' if typ=='cylinder' else 'box'
 if typ=='box':bevel=o.modifiers.new('Edge rounding','BEVEL');bevel.width=.025;bevel.segments=3
 else:
  for f in o.data.polygons:f.use_smooth=True
 return o
def box(name,pos):
 o=root(name,pos,mass=.8);shape(o,'box',(.42,.30,.28),(0,0,.14),'kraft');shape(o,'sealing_tape',(.045,.302,.002),(0,0,.281),'cream');return o
def vessel(name,pos,r=.09,h=.09,mat='white',mass=.15):
 o=root(name,pos,mass=mass);shape(o,'bottom',(r*2,r*2,.012),(0,0,.006),mat,'cylinder')
 for i in range(24):
  a=i*math.tau/24;v=shape(o,'wall_'+str(i),(.012,2*r*math.tan(math.pi/24)+.003,h),((r-.006)*math.cos(a),(r-.006)*math.sin(a),h/2),mat);v.rotation_euler.z=a
 return o
def bottle(name,pos,soap=False):
 o=root(name,pos,mass=.2 if soap else .08);shape(o,'body',(.065,.065,.15),(0,0,.075),'green' if soap else 'blue','cylinder');shape(o,'neck',(.027,.027,.045),(0,0,.168),'white','cylinder');shape(o,'cap',(.036,.036,.02),(0,0,.198),'black','cylinder')
 if soap:shape(o,'pump',(.075,.018,.016),(.015,0,.222),'white')
 return o
def doll(name,pos,scale=1):
 o=root(name,pos,mass=.14*scale);shape(o,'body',(.13*scale,.095*scale,.15*scale),(0,0,.105*scale),'toy','sphere');shape(o,'head',(.13*scale,)*3,(0,0,.22*scale),'toy','sphere')
 for a in [-1,1]:
  shape(o,'ear',(.046*scale,)*3,(a*.045*scale,0,.273*scale),'cream','sphere');shape(o,'arm',(.075*scale,.07*scale,.11*scale),(a*.085*scale,0,.13*scale),'toy','sphere');shape(o,'foot',(.075*scale,.09*scale,.07*scale),(a*.046*scale,-.015*scale,.036*scale),'cream','sphere');shape(o,'eye',(.012*scale,)*3,(a*.025*scale,-.062*scale,.23*scale),'black','sphere')
 return o
def tray(name,pos,dim=(.5,.36,.22)):
 o=root(name,pos,mass=.4);x,y,z=dim;shape(o,'base',(x,y,.015),(0,0,.0075),'blue')
 for a in [-1,1]:shape(o,'side',(.015,y,z),(a*(x-.015)/2,0,z/2),'blue');shape(o,'end',(x-.03,.015,z),(0,a*(y-.015)/2,z/2),'blue')
 return o
new=[];presets={};bindings={}
def obj(name):return next(o for o in s.objects if o.get('task_instance')==name)
def tabletop(name):
 o=obj(name);bpy.context.view_layer.update();pts=[c.matrix_world@Vector(v) for c in o.children_recursive if c.type=='MESH' for v in c.bound_box];return max(v.z for v in pts)
if key in ['reference_apartment']:
 ref=key=='reference_apartment';table=obj('dining_table').matrix_world.translation;tz=tabletop('dining_table')+.006;bx,by=(1.75,9.05) if ref else (.914,7.569)
 box('H_carton',(table.x,table.y+.35,tz));vessel('H_bowl',(table.x-.2,table.y-.35,tz));vessel('H_cup',(table.x+.2,table.y-.35,tz),.037,.11,'blue',.1);bottle('H_bottle',(table.x+.25,table.y+.3,tz))
 soap=bottle('H_soap',((.43,2.85,.86) if ref else (3.7,8.8,.86)),True)
 # Start the soap on its side on a reachable table; the reset preserves the task's tilted state.
 soap.location=(table.x-.28,table.y+.1,tz+.034);soap.rotation_euler.y=math.pi/2
 doll('H_doll_bed',(bx,by,.60));doll('H_doll_floor',((2.65,8.0,.005) if ref else (1.9,7.7,.005)))
 toyarea=(4.45,4.8) if ref else (6.9,6.5)
 doll('H_doll_large',(*toyarea,.005),1.15);doll('H_doll_small',(toyarea[0]+.32,toyarea[1],.005),.7);tray('H_toy_bin',(toyarea[0],toyarea[1]-.65,.005),(.58,.42,.28))
 fruit=root('H_fruit',(7.94,3.2,.49) if ref else (9.92,9.67,1.18),mass=.08);shape(fruit,'apple',(.075,.075,.075),(0,0,.0375),'red','sphere')
 trashpos=(6.85,3.2,0) if ref else (8.7,6.8,0);bin=tray('H_trash',trashpos,(.31,.32,.46));del bin['sim_joint'];bin['mass']=8
 lid=root('H_trash_lid',(0,.15,.47),'hinge',.12,bin);lid['axis']=(-1,0,0);lid['range']=(0,90);lid['damping']=.15;lid['stiffness']=.25;shape(lid,'lid',(.34,.34,.02),(0,-.15,0),'metal')
 pedal=root('H_trash_pedal',(0,0,.09),'hinge',.08,bin);pedal['axis']=(1,0,0);pedal['range']=(0,15);pedal['damping']=.08;shape(pedal,'pedal',(.15,.25,.018),(0,-.15,0),'black')
 s['hb_equalities']=json.dumps([{'name':'trash_pedal_linkage','joint1':'H_trash_lid_joint','joint2':'H_trash_pedal_joint','polycoef':'0 6 0 0 0'}])
 if not ref:
  # Append the existing authored washer assembly before generating either simulation model.
  with bpy.data.libraries.load(str(R/'source/blender_master/reference_apartment.blend'),link=False) as (src,dst):dst.objects=[n for n in src.objects if n.startswith('HB_washer') or n.startswith('reference_apartment_details_visual_')]
  loaded=[o for o in dst.objects if o];roots=[o for o in loaded if o.get('task_instance')=='washer'];w=roots[0];keep={w,*w.children_recursive}
  for o in loaded:
   if o in keep:s.collection.objects.link(o);tag(o)
   else:bpy.data.objects.remove(o,do_unlink=True)
  old=w.matrix_world.copy();w.parent=None;w.matrix_world=old;w.location=(1.1,10.85,.015)
  # Basin floor and sides are authored physical parts, not a filled collision box.
  basin=root('H_sink_basin',(9.98,8.80,.63),kind=None);shape(basin,'floor',(.44,.44,.012),(0,0,0),'metal')
  for a in [-1,1]:shape(basin,'wall_x',(.012,.44,.17),(a*.22,0,.08),'metal');shape(basin,'wall_y',(.44,.012,.17),(0,a*.22,.08),'metal')
 bindings={'table':'dining_table','bed':'left_bed' if ref else 'upper_twin_bed_a','bedside':'left_side_table' if ref else 'upper_twin_bedside_a','sofa':'living_sofa','coffee':'coffee_table' if ref else 'living_coffee_table','sink':'kitchen_sink' if ref else 'H_sink_basin','fridge':'fridge_door_0' if ref else 'kitchen_fridge_part0__rc__fridge_left_door','washer':'washer_door_0'}
 presets['H03']={'H_soap':{'position':list(soap.location),'quaternion':[math.sqrt(.5),0,math.sqrt(.5),0]}}
elif key=='office':
 board=obj('O05')
 for row in range(4):
  for col in range(6):
   mark=root(f'WB_MARK_{row}_{col}',(-.25+col*.1,-.045,.43+row*.085),kind=None,parent=board);v=shape(mark,'ink',(.065,.001,.012),(0,0,0),'ink');v['hb_no_collision']=True
elif key=='factory':
 existing=next((o for o in s.objects if o.get('task_instance')=='F11'),None)
 if existing:existing['sim_joint']='free';existing['mass']=.8
 else:box('F11',(3.4,2.2,.005))
 presets['I05']={'F10':{'position':[5.2,7.1,.76],'quaternion':[1,0,0,0]}}
 presets['I10']={'F11':{'position':[2.,2.,.81],'quaternion':[1,0,0,0]},'F13':{'position':[3.1,3.,.052],'quaternion':[1,0,0,0]},'F14':{'position':[3.4,3.,.02],'quaternion':[1,0,0,0]},'F15':{'position':[3.7,3.,.005],'quaternion':[1,0,0,0]}}
else:
 presets['R10']={name:{'position':[3.9+dx,1.6,.026],'quaternion':[1,0,0,0]} for name,dx in [('R20',-.13),('R23',0),('R21',.13)]}
s['hb_task40_bindings']=json.dumps(bindings);s['hb_task40_resets']=json.dumps(presets);s['hb_task40_revision']='40 tasks: 3 low + 5 medium + 2 high per domain; basket upper deck confirmed'
bpy.context.view_layer.update()
for o in s.objects:
 if o.get('sim_body'):o['hb_body_id']=str(o.get('task_instance',o.name))
bpy.ops.wm.save_as_mainfile(filepath=str(p));print('AUTHORED_TASK40',key,flush=True)
