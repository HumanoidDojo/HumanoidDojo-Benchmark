import bpy,json,sys,math
from pathlib import Path
R=Path(__file__).resolve().parents[2];key=sys.argv[1];p=R/'source/blender_master'/f'{key}.blend';bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene;r=json.loads(s.get('hb_task40_resets','{}'))
if key=='office':
 r['O03']={'O14':{'position':[6.45,1.45,.75],'quaternion':[1,0,0,0]}}
 s['hb_task40_joint_resets']=json.dumps({'O04':{'O04__office_storage_left_joint':math.radians(85),'O04__office_storage_right_joint':math.radians(85)}})
if key=='factory':
 name=next(o['task_instance'] for o in s.objects if o.get('task_instance')=='STOCK_F02_1_2')
 r['I07']={name:{'position':[.7,3.7,.005],'quaternion':[1,0,0,0]}}
s['hb_task40_resets']=json.dumps(r);bpy.ops.wm.save_as_mainfile(filepath=str(p))
