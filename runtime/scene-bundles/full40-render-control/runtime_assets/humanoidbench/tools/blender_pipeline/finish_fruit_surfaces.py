import bpy,math
from pathlib import Path
R=Path(__file__).resolve().parents[2]
for sc in ['reference_apartment']:
 p=R/'source/blender_master'/f'{sc}.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
 if s.get('hb_fruit_normals'):continue
 for o in s.objects:
  if o.name=='H_fruit_lemon_detailed_skin':
   for face in o.data.polygons:face.flip()
   o.data.update()
  if o.name=='H_fruit_banana_detailed_skin':
   for j in range(41):
    v=j/40
    for i in range(65):
     a=math.tau*i/64;rr=.017*math.sin(math.pi*v)**.65*(1+.05*math.cos(5*a));o.data.vertices[j*65+i].co=(.155*(v-.5),.035*(1-(2*v-1)**2)+rr*math.cos(a),.018+rr*math.sin(a))
   o.data.update()
 s['hb_fruit_normals']=True;bpy.ops.wm.save_as_mainfile(filepath=str(p))
