import bpy,math
from pathlib import Path
R=Path(__file__).resolve().parents[2]
for sc in ['reference_apartment']:
 p=R/'source/blender_master'/f'{sc}.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
 if s.get('hb_banana_curve'):continue
 root=next(o for o in s.objects if o.get('task_instance')=='H_fruit_banana');root['grasp']=[0,0,.020]
 for o in root.children:
  if o.name=='H_fruit_banana_detailed_skin':
   for j in range(41):
    v=j/40
    for i in range(65):
     a=math.tau*i/64;rr=.017*math.sin(math.pi*v)**.65*(1+.05*math.cos(5*a));o.data.vertices[j*65+i].co=(.155*(v-.5),rr*math.cos(a),.018+.035*(2*v-1)**2+rr*math.sin(a))
   o.data.update()
  elif o.get('hb_collision_only'):o.location.y=0;o.location.z=.018+.035*(2*o.location.x/.155)**2
 bpy.ops.mesh.primitive_cone_add(vertices=12,radius1=.003,radius2=.002,depth=.012);o=bpy.context.object;o.name='Banana dark stalk';o.parent=root;o.location=(-.081,0,.057);o.rotation_euler.y=-.6;o['hb_no_collision']=True;o.data.materials.append(bpy.data.materials['FruitStem_brown'])
 s['hb_banana_curve']=True;bpy.ops.wm.save_as_mainfile(filepath=str(p))
