"""Corrections driven by task-reset contact audit; edits Blender sources only."""
import bpy,json,sys,math
from pathlib import Path
R=Path(__file__).resolve().parents[2];key=sys.argv[1];p=R/'source/blender_master'/f'{key}.blend'
bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False);s=bpy.context.scene
O={o.get('task_instance',o.name):o for o in s.objects if o.get('sim_body')};r=json.loads(s.get('hb_task40_resets','{}'))
def move(n,p):O[n].location=p
def reset(t,n,p):r.setdefault(t,{})[n]={'position':p,'quaternion':[1,0,0,0]}
if key=='office':
 O['O12'].rotation_euler=(0,0,0);move('O12',(1.48,2.30,.752))
if key=='retail':
 reset('R10','R20',(3.75,1.6,.026));reset('R10','R23',(3.93,1.6,.026));reset('R10','R21',(4.075,1.6,.026))
if key=='factory':move('F11',(.95,5.12,.13));reset('I10','F11',(.95,5.12,.13))
if key=='reference_apartment':move('H_toy_bin',(2.8,10.7,.012));reset('H09','H_toy_bin',(2.8,10.7,.012))
if key=='three_bedroom_v10':
 move('C2_water_1',(7.90,8.05,.761));move('H_trash',(7.65,6.55,.012))
 move('washer',(8.1,11.10,.015));O['washer'].rotation_euler.z=-math.pi/2
s['hb_task40_resets']=json.dumps(r)
bpy.ops.wm.save_as_mainfile(filepath=str(p))
