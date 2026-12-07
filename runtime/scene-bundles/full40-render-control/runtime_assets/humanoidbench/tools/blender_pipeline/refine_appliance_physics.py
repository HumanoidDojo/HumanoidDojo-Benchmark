"""Author stable small-mechanism masses and portable knob travel in Blender."""
import bpy,json
from pathlib import Path
R=Path(__file__).resolve().parents[2];p=R/'source/blender_master/three_bedroom_v10.blend'
bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False)
for ob in bpy.context.scene.objects:
 if not ob.get('hb_seed'):continue
 d=json.loads(ob['hb_seed']);name=str(ob.get('task_instance',''))
 if 'kitchen_sink_hinge' in name:
  d.update(mass=.05,ipos=d['joints'][0]['pos'],inertia=[.001]*3);ob['mass']=.05
 if 'handle_joint_carrier_' in name:
  d.update(mass=.005,ipos=d['joints'][0]['pos'],inertia=[.00001]*3);ob['mass']=.005
 if 'knob_' in name:
  for j in d['joints']:
   if j['range'][1]>3.14159:j['range'][1]=2.617993878 # 150 degrees, portable across both solvers
 ob['hb_seed']=json.dumps(d)
bpy.ops.wm.save_as_mainfile(filepath=str(p))
