import bpy,json,sys,math
from pathlib import Path
from mathutils import Vector
R=Path(__file__).resolve().parents[2];key=sys.argv[1];p=R/'source/blender_master'/f'{key}.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
if s.get('hb_rev29_casters'):raise SystemExit('already')
O={o.get('task_instance',o.name):o for o in s.objects if o.get('sim_body')}
for n,o in list(O.items()):
 if '_wheel_' not in n:continue
 # Front cart casters and all office-chair casters can swivel freely; rear cart wheels track forward.
 if key=='factory' and int(n.rsplit('_',1)[1])>=2:continue
 par=o.parent;pos=o.location.copy();sw=bpy.data.objects.new(n+'_swivel',None);s.collection.objects.link(sw);sw.parent=par;sw.location=pos;sw['sim_body']=True;sw['task_instance']=sw.name;sw['hb_body_id']=sw.name;sw['sim_joint']='hinge';sw['axis']=(0,0,1);sw['range']=(-180,180);sw['limited']=False;sw['mass']=.03;sw['damping']=.0002;sw['frictionloss']=.00005
 o.parent=sw;o.location=(-.018,0,0)
 # Opposite-side body can be ignored only for mechanically adjacent castor/frame pairs.
 ex=json.loads(s.get('hb_contact_exclusions','[]'));ex.append([n,str(par.get('task_instance',par.name))]);s['hb_contact_exclusions']=json.dumps(ex)
s['hb_rev29_casters']=True;bpy.ops.wm.save_as_mainfile(filepath=str(p))
