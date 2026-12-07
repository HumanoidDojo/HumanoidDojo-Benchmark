"""Physics-only stage predicates; independent of commanded targets and elapsed phases."""
import numpy as np
import mujoco
from .i10_pallet import PalletPlacement
class Evaluator:
 def __init__(self,e,geometry):
  self.e=e;self.m=e.model;self.d=e.data;self.g=geometry;self.initial={};self.evidence={};self.previous_contacts={}
  self._i10_pallet=PalletPlacement(self) if PalletPlacement.applies(e.task) else None
 def register(self,names):
  for n in names:
   lo,hi=self.g.bounds(n);self.initial[n]={'bottom':float(lo[2]),'center':((lo+hi)/2).copy(),'rotation':self.d.xmat[self.m.body(n).id].reshape(3,3).copy()}
 def contacts(self,name):
  ids=set(self.g.ids(name));sides=set();others=set();handle_sides=set();handle=self.g.grasp(name,True)
  for i,c in enumerate(self.d.contact):
   from humanoidbench.deformable import contact_names
   names=contact_names(self.m,c)
   if c.geom1 not in ids and c.geom2 not in ids and name not in names:continue
   b=names[1] if c.geom1 in ids or names[0]==name else names[0]
   f=np.zeros(6);mujoco.mj_contactForce(self.m,self.d,i,f)
   if abs(f[0])<.0001:continue
   others.add(b)
   for side in ['left','right']:
    if b.startswith('g1_'+side+'_') and any(part in b for part in ['hand','wrist','elbow','shoulder']):
     sides.add(side)
     if np.linalg.norm(c.pos-handle)<.12:handle_sides.add(side)
  return sides,others,handle_sides
 def speed(self,name):
  v=np.zeros(6);mujoco.mj_objectVelocity(self.m,self.d,mujoco.mjtObj.mjOBJ_BODY,self.m.body(name).id,v,0);return float(np.linalg.norm(v[3:])),float(np.linalg.norm(v[:3]))
 def position_ok(self,name,dest,mode):
  if self._i10_pallet and self._i10_pallet.matches(name,dest,mode):return self._i10_pallet.evaluate()
  lo,hi=self.g.bounds(name);a,b=self.g.region(dest,mode);center=(lo+hi)/2
  xy=bool(np.all(lo[:2]>=a[:2]-.025) and np.all(hi[:2]<=b[:2]+.025))
  height=bool(lo[2]>=a[2]-.04 and lo[2]<=a[2]+.08)
  if mode=='inside':height=bool(lo[2]>=a[2]-.04 and hi[2]<=b[2]+.035)
  return xy and height,{'bounds':[lo.tolist(),hi.tolist()],'target_region':[a.tolist(),b.tolist()]}
 def check(self,stage,context):
  r10=None
  if (self.e.task or {}).get('id')=='R10':
   from .r10_cart import CartProtocol
   if not hasattr(self,'_r10_cart'):self._r10_cart=CartProtocol(self)
   r10=self._r10_cart;r10.capture()
  kind=stage['kind'];name=stage['object'];sides,others,handles=self.contacts(name);lo,hi=self.g.bounds(name);v,w=self.speed(name);ev={'contacts':sorted(sides),'other_contact_bodies':sorted(others),'linear_speed':v,'angular_speed':w};ok=False
  hand=stage.get('hand','right');wanted={'left','right'} if hand=='both' else {hand};vertical=float(self.d.xmat[self.m.body(name).id].reshape(3,3)[2,2])>.92
  if kind in ['grasp','hold']:
   delta=float(lo[2]-self.initial[name]['bottom']);nonsupport=not any(not x.startswith('g1_') for x in others)
   lift_ok=delta>=float(stage['min_lift_m']) if 'min_lift_m' in stage else delta>.08
   ok=wanted.issubset(handles if stage.get('handle') else sides) and lift_ok and nonsupport
   if hand!='both':ok=ok and any(x.startswith('g1_'+hand+'_') and ('hand' in x or 'wrist' in x) for x in others)
   if stage.get('vertical'):
    context['invalid_file_grip']=context.get('invalid_file_grip',False) or bool(sides-wanted)
    ok=ok and vertical and len(sides)==1 and not context['invalid_file_grip']
   ev.update(lift_m=delta,min_lift_m=float(stage.get('min_lift_m',.08)),no_environment_support=nonsupport,vertical=vertical)
  elif kind in ['place','cargo','contents']:
   if kind=='contents':
    checks={x:self.position_ok(x,name,'inside')[0] for x in stage['items']};ok=all(checks.values());ev['contained_items']=checks
   else:
    location,details=self.position_ok(name,stage['destination'],stage.get('mode','surface'));ev.update(details)
    if self._i10_pallet and self._i10_pallet.matches(name,stage['destination'],stage.get('mode','surface')):
     support=details['destination_support']
    else:
     destination_bodies={self.m.body(self.m.geom_bodyid[g]).name for g in self.g.ids(stage['destination'])}
     support=bool(destination_bodies&others) or stage.get('mode')=='beside' and any(not x.startswith('g1_') for x in others)
    ok=location and not sides and v<.08 and w<.25 and support;ev.update(location_ok=location,released=not sides,destination_support=support)
    if stage.get('upright'):ok=ok and vertical;ev['vertical']=vertical
    if stage.get('lid'):
     j=self.m.body_jntadr[self.m.body(stage['lid']).id];opened=abs(self.d.qpos[self.m.jnt_qposadr[j]])>.35;ok=ok and opened;ev['lid_open']=bool(opened)
  elif kind=='drawer_open':
   goal=self.e.task['goals']['drawer_extract'];j=self.m.body_jntadr[self.m.body(name).id]
   value=float(self.d.qpos[self.m.jnt_qposadr[j]])
   context['touched_handle']=context.get('touched_handle',False) or bool(handles)
   ok=value>=goal['open_distance_m'] and context['touched_handle'];ev.update(drawer_open_m=value,handle_contact_observed=context['touched_handle'])
  elif kind=='extract_hold':
   from humanoidbench.benchmark_extensions import outside_drawer
   clear,detail=outside_drawer(self.m,self.d,self.g,self.e.task['goals']['drawer_extract'])
   ok=clear and bool(sides) and not any(not x.startswith('g1_') for x in others) and v<.08 and w<.25
   ev.update(detail)
  elif kind=='scan':
   from humanoidbench.benchmark_extensions import BarcodeRead,barcode_alignment
   goal=self.e.task['goals']['barcode_scan'];sensor=context.setdefault('barcode_sensor',BarcodeRead())
   aligned,detail=barcode_alignment(self.m,self.d,goal)
   controlled=bool(sides) and not any(not x.startswith('g1_') for x in others)
   optical_hit=goal.get('completion_policy')=='optical_hit'
   valid=aligned if optical_hit else aligned and controlled
   ok,detail=sensor.update(float(self.d.time),valid,detail,0. if optical_hit else goal.get('dwell_s',.5))
   ev.update(detail,completion_policy=goal.get('completion_policy','controlled_dwell'),hand_contact_required=not optical_hit,scanner_controlled=controlled)
  elif kind=='open':
   j=self.m.body_jntadr[self.m.body(name).id];value=float(self.d.qpos[self.m.jnt_qposadr[j]]);delta=abs(value-context['initial_joint']);context['touched_handle']=context.get('touched_handle',False) or bool(handles)
   ok=delta>.65 and context['touched_handle'];ev.update(joint_delta_rad=delta,handle_contact_observed=context['touched_handle'])
  elif kind=='upright':
   ok=vertical and not sides and v<.06 and w<.2 and abs(lo[2]-self.initial[name]['bottom'])<.12;ev.update(vertical=vertical,released=not sides)
  elif kind=='magnet':
   ok=stage['destination'] in others and not sides and v<.05 and np.linalg.norm(self.e.magnet.previous)>.1;ev['magnetic_force_N']=float(np.linalg.norm(self.e.magnet.previous))
  elif kind=='wipe':
   coverage=self.e.whiteboard.coverage;ok=coverage>=.7 and bool(sides);ev['erased_fraction']=coverage
  elif kind=='push':
   dist=float(np.linalg.norm(self.g.center(name)[:2]-context['goal']));context['pushed_contact']=context.get('pushed_contact',False) or bool(sides)
   movement=float(np.linalg.norm(self.g.center(name)[:2]-context['start_center'][:2]));ok=dist<.2 and v<.08 and context['pushed_contact'] and movement>.5;ev.update(target_distance=dist,displacement=movement,robot_contact_observed=context['pushed_contact'])
  elif kind=='pedal':
   foot=any('g1_' in x and ('ankle' in x or 'foot' in x) for x in others);lid=stage['lid'];j=self.m.body_jntadr[self.m.body(lid).id];angle=abs(float(self.d.qpos[self.m.jnt_qposadr[j]]));ok=foot and angle>.35;ev.update(foot_contact=foot,lid_angle=angle)
  elif kind=='pedal_release':
   j=self.m.body_jntadr[self.m.body(stage['lid']).id];angle=abs(float(self.d.qpos[self.m.jnt_qposadr[j]]));ok=angle<.12 and not any('g1_' in x for x in others);ev['lid_angle']=angle
  elif kind=='cross':
   pelvis=self.d.xpos[self.m.body('g1_pelvis').id];dist=float(np.linalg.norm(pelvis[:2]-context['goal']));signed=float((pelvis[:2]-context['door_center'])@context['normal']);ok=dist<.25 and signed>.35;ev.update(distance_to_goal=dist,door_plane_distance=signed)
  elif kind=='navigate':
   pelvis=self.d.xpos[self.m.body('g1_pelvis').id];dist=float(np.linalg.norm(pelvis[:2]-context['goal']));rot=self.d.xmat[self.m.body('g1_pelvis').id].reshape(3,3);heading=context['look'][:2]-pelvis[:2];heading/=max(np.linalg.norm(heading),1e-6);align=float(rot[:2,0]@heading);ok=dist<.18 and align>.94;ev.update(distance=dist,heading_alignment=align)
  if stage.get('basket'):
   basket=stage['basket'];bs,_,_=self.contacts(basket);bl,_=self.g.bounds(basket);carried='left' in bs and bl[2]-self.initial[basket]['bottom']>.08
   context['basket_lost']=context.get('basket_lost',False) or not carried
   ok=ok and not context['basket_lost'];ev['basket_continuously_held']=not context['basket_lost']
  return r10.check(stage,bool(ok),ev) if r10 is not None else (bool(ok),ev)
