"""Normalize authoring body names and explicit serial mechanisms for both engines."""
import bpy,json,sys,copy
from pathlib import Path
R=Path(__file__).resolve().parents[2];key=sys.argv[1];p=R/'source/blender_master'/f'{key}.blend'
bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False)
for ob in list(bpy.context.scene.objects):
 if ob.get('task_instance')=='world':ob['task_instance']='architecture_world';ob['hb_body_id']='architecture_world'
 if not ob.get('hb_seed'):continue
 data=json.loads(ob['hb_seed'])
 if any(j['type']=='free' for j in data['joints']):
  world=ob.matrix_world.copy();ob.parent=None;ob.matrix_world=world
 if len(data['joints'])<=1:continue
 # Make serial joint carriers explicit in Blender rather than constraining one rigid body twice.
 world=ob.matrix_world.copy();parent=ob.parent
 for i,j in enumerate(data['joints'][:-1]):
  carrier=bpy.data.objects.new(ob.name+'_joint_carrier_'+str(i),None);bpy.context.scene.collection.objects.link(carrier);carrier.parent=parent;carrier.matrix_world=world
  name=data['name']+'_joint_carrier_'+str(i);seed=copy.deepcopy(data);seed.update(name=name,mass=.0001,inertia=[.000001]*3,ipos=[0,0,0],iquat=[1,0,0,0],joints=[j],collisions=[],sites=[])
  carrier['sim_body']=True;carrier['sim_joint']=j['type'];carrier['task_instance']=name;carrier['hb_body_id']=name;carrier['hb_seed']=json.dumps(seed);carrier['mass']=.0001;parent=carrier
 ob.parent=parent;ob.matrix_world=world;data['joints']=data['joints'][-1:];ob['hb_seed']=json.dumps(data)
bpy.context.view_layer.update();bpy.ops.wm.save_as_mainfile(filepath=str(p))
