"""Explicit complete task programs. No runtime pose or prop force commands."""
from humanoidbench.tasks import spec

def program(scene,task):
 s=spec(scene,task);o=s['objects'];steps=[]
 def add(kind,**kw):steps.append(dict(kind=kind,**kw))
 def nav(obj):add('navigate',object=obj)
 def grasp(obj,hand='right',handle=False,vertical=False):
  nav(obj);add('grasp',object=obj,hand=hand,handle=handle,vertical=vertical)
 def place(obj,dest,mode='surface',hand='right'):
  nav(dest);add('place',object=obj,destination=dest,mode=mode,hand=hand)
 def move(obj,dest,mode='surface',hand='right',**kw):grasp(obj,hand,**kw);place(obj,dest,mode,hand)
 def door(obj):nav(obj);add('open',object=obj,hand='right')
 def push(obj,dest=None):
  goal=s.get('goals',{}).get('push',{}).get(obj,{})
  nav(obj);add('push',object=obj,destination=goal.get('destination',dest),**({'goal_xy':goal['position_xy']} if 'position_xy' in goal else {}))
 if task=='H01':grasp(o[0],'both');add('hold',object=o[0],hand='both')
 elif task=='H02':move(*o,mode='inside')
 elif task=='H04':grasp(o[0]);add('upright',object=o[0],hand='right')
 elif task in ['H05','H06']:move(*o)
 elif task=='H03':move(*o,handle=True)
 elif task=='H07':door(o[0])
 elif task=='H08':door(o[0]);move(o[1],o[2],mode='inside')
 elif task=='H09':
  move(o[0],o[1],mode='inside')
  move(o[1],o[2],hand='both');add('contents',object=o[1],items=o[:1])
 elif task=='H10':
  grasp(o[0]);nav(o[1]);add('pedal',object=o[3],lid=o[2],hold=True);add('place',object=o[0],destination=o[1],mode='inside',hand='right',lid=o[2]);add('pedal_release',object=o[3],lid=o[2])
 elif task=='O02':
  nav(o[0]);add('grasp',object=o[0],hand='right',min_lift_m=.03,required_stable_seconds=.5)
 elif task in ['O01','R01','R02']:move(*o,mode='inside')
 elif task=='O08':
  nav(o[0]);add('drawer_open',object=o[0],hand='right')
  grasp(o[1]);add('extract_hold',object=o[1],hand='right')
 elif task=='R08':
  if s.get('goals',{}).get('barcode_scan',{}).get('completion_policy')=='optical_hit':
   # Pickup is an actuator strategy inside scan, never a success prerequisite.
   add('scan',object=o[0],destination=o[1],hand='right',prepare_grasp=True,required_stable_seconds=0.)
  else:
   grasp(o[0],handle=True);add('scan',object=o[0],destination=o[1],hand='right')
 elif task in ['I01','I02','I03']:move(o[0],o[1],mode='inside')
 elif task=='O03':grasp(o[0]);nav(o[1]);add('magnet',object=o[0],destination=o[1],hand='right')
 elif task=='O04':move(*o)
 elif task=='O05':move(*o,hand='both',mode='surface')
 elif task=='O06':push(o[0],o[2])
 elif task=='O07':
  door(o[0]);door(o[1]);grasp(o[2]);add('hold',object=o[2],hand='right')
 elif task=='O09':move(*o)
 elif task=='O10':grasp(o[0]);nav(o[1]);add('wipe',object=o[0],destination=o[1],hand='right')
 elif task=='R03':grasp(o[0],handle=True);add('hold',object=o[0],hand='right',handle=True)
 elif task in ['R04','R05']:move(*o)
 elif task=='R09':move(*o,mode='inside')
 elif task=='R07':door(o[0]);move(o[1],o[2])
 elif task=='R06':move(*o,handle=True)
 elif task=='R10':
  # This scripted route pushes to the checkout before unloading. Arrival is
  # instantaneous; independent box handling keeps earlier acquisition evidence.
  push(o[0],o[-1])
  steps[-1]['required_stable_seconds']=0.
  for x in o[1:-1]:move(x,o[-1])
 elif task in ['I04','I05','I07']:move(*o,hand='both')
 elif task=='I06':door(o[0]);add('cross',object=o[0])
 elif task=='I08':push(o[0])
 elif task=='I09':
  for x in o[:3]:move(x,o[3],mode='inside')
  move(o[3],o[4],hand='both',mode='upper');add('contents',object=o[3],items=o[:3]);push(o[4]);add('contents',object=o[3],items=o[:3]);add('cargo',object=o[3],destination=o[4],mode='upper')
 elif task=='I10':
  grasp(o[0],hand='both')
  steps[-1]['min_lift_m']=.04
  place(o[0],o[1],hand='both')
 else:raise ValueError(task)
 # Recheck all final placements so an earlier success cannot hide a later drop.
 final_placements={}
 for st in steps:
  if st['kind']=='place':final_placements[st['object']]=st
 for obj,st in final_placements.items():add('cargo',object=obj,destination=st['destination'],mode=st['mode'],upright=st.get('upright',False))
 return dict(id=task,scene=scene,instruction=s['instruction'],constraints=s['constraints'],steps=steps)
