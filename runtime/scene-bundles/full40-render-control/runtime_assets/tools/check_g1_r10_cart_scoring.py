"""Controlled MuJoCo contact snapshots for the R10 cart scoring protocol.

The fixture authors trajectory snapshots; it is not a robot-policy rollout.
Every contact/support predicate is decoded from a genuine solved MuJoCo state.
"""
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import mujoco
import numpy as np

sys.path.insert(0, '/home/wbc/projects/humanoidbench')
from g1_r10_cart_scoring import GOAL_DEFAULTS
from g1_scoring_observer import SceneScoringObserver

XML = '''<mujoco><option timestep=".01" cone="elliptic"/><worldbody>
<body name="Architecture"><geom type="box" pos="5 5 -.05" size="10 10 .05"/></body>
<body name="R01" pos="2.2 1.5 0"><geom name="retail_c252" type="box" pos="0 0 .885" size=".5 .5 .025"/></body>
<body name="R10_shopping_cart" pos="4.68 1.5 0" quat="0 0 0 1"><freejoint/>
 <geom type="box" pos="0 0 .54" size=".30 .24 .01" mass="8"/>
 <geom name="R10_cart_handle_bar" type="capsule" fromto="-.37 -.235 .91 -.37 .235 .91" size=".019" mass=".5"/>
 <site name="R10_shopping_cart_push_handle" pos="-.37 0 .91"/>
 <body name="R10_cart_wheel_front_left" pos=".25 .22 .0599"><geom type="sphere" size=".06" mass=".2"/></body>
 <body name="R10_cart_wheel_front_right" pos=".25 -.22 .0599"><geom type="sphere" size=".06" mass=".2"/></body>
 <body name="R10_cart_wheel_rear_left" pos="-.25 .22 .0599"><geom type="sphere" size=".06" mass=".2"/></body>
 <body name="R10_cart_wheel_rear_right" pos="-.25 -.22 .0599"><geom type="sphere" size=".06" mass=".2"/></body>
</body>
<body name="R20" pos="4.68 1.36 .5499"><freejoint/><geom type="box" pos="0 0 .11" size=".04 .06 .11" mass=".2"/></body>
<body name="R23" pos="4.68 1.64 .5499"><freejoint/><geom type="box" pos="0 0 .11" size=".04 .06 .11" mass=".2"/></body>
<body name="g1_pelvis" pos="8 8 .8"/>
<body name="g1_right_hand_palm_link" pos="5.08 1.5 .91"><geom type="box" size=".018 .018 .018"/></body>
<body name="g1_left_hand_palm_link" pos="8 8 1"><geom type="box" size=".018 .018 .018"/></body>
</worldbody></mujoco>'''

# Match the checkout top and the two reported X bounds. Both boxes fail the
# former authored [2.25, 2.65] X region; R23 overhangs the real top's 2.72 edge.
TABLE_SUPPORT_XML = XML.replace(
    '<body name="R01" pos="2.2 1.5 0"><geom name="retail_c252" type="box" pos="0 0 .885" size=".5 .5 .025"/></body>',
    '<body name="R01" pos="1.7 1.5 0"><geom name="retail_c252" type="box" pos="0 0 .885" size="1.02 .42 .025"/>'
    '<geom name="wrong_checkout_shelf" type="box" pos="0 .8 .885" size=".2 .15 .025"/></body>'
    '<body name="WrongCheckout" pos=".2 1.5 0"><geom name="wrong_checkout_top" type="box" pos="0 0 .885" size=".3 .3 .025"/></body>')
TABLE_SUPPORT_XML = TABLE_SUPPORT_XML.replace(
    '<body name="R20" pos="4.68 1.36 .5499"><freejoint/><geom type="box" pos="0 0 .11" size=".04 .06 .11" mass=".2"/></body>',
    '<body name="R20" pos="4.68 1.36 .5499"><freejoint/><geom type="box" pos="0 0 .11" size=".0578 .06 .11" mass=".2"/></body>')
TABLE_SUPPORT_XML = TABLE_SUPPORT_XML.replace(
    '<body name="R23" pos="4.68 1.64 .5499"><freejoint/><geom type="box" pos="0 0 .11" size=".04 .06 .11" mass=".2"/></body>',
    '<body name="R23" pos="4.68 1.64 .5499"><freejoint/><geom type="box" pos="0 0 .11" size=".1243 .06 .11" mass=".2"/></body>')
REPORTED_CHECKOUT_BOXES = {
    'R20':dict(x=2.1207,y=1.3,lo=2.0629,hi=2.1785,grip_offset=.0728),
    'R23':dict(x=2.6313,y=1.7,lo=2.5070,hi=2.7556,grip_offset=.1393),
}


def reported_checkout_fixture():
    return Fixture(TABLE_SUPPORT_XML,placement=dict(local_min=[.55,-.42,.91],
                                                    local_max=[.95,.42,1.3]))


BACKWARD_CORRECTION_CHECKPOINTS = (4.38, 4.62, 4.18, 4.45, 3.78, 4.08, 3.18)
# Read-only load snapshot from the falsely rejected R10 episode
# retail_R10_20261123_194433_29d813 / f51670f458374254881c0869d3384a89.
REPORTED_WHEEL_LOADS = {
    'R10_cart_wheel_front_left':30.456394393774936,
    'R10_cart_wheel_front_right':25.58129539216036,
    'R10_cart_wheel_rear_left':3.16393697654755,
    'R10_cart_wheel_rear_right':0.,
}


class Fixture:
    def __init__(self,xml=XML,placement=None):
        m=mujoco.MjModel.from_xml_string(xml);d=mujoco.MjData(m)
        self.e=SimpleNamespace(model=m,data=d,size=[12,12,3],catalog={},task=dict(id='R10',objects=['R10_shopping_cart','R20','R23','R01'],goals={'r10_cart':copy.deepcopy(GOAL_DEFAULTS),'placement':{'R01':{'local_min':[-.4,-.4,.91],'local_max':[.4,.4,1.3]}}},constraints=[]))
        if placement is not None:self.e.task['goals']['placement']['R01']=copy.deepcopy(placement)
        mujoco.mj_forward(m,d)
        self.o=SceneScoringObserver(self.e,dict(sample_hz=100,grasp_hold_s=.15,hold_s=1.)).start()
        self.time=0.;self.cart_x=4.68;self.cart_velocity=np.zeros(6);self.box_velocities={}
        self.source_hook=None
    def pose(self,name,xyz):
        m,d=self.e.model,self.e.data;b=m.body(name).id;j=int(m.body_jntadr[b])
        if j>=0:
            a=int(m.jnt_qposadr[j]);d.qpos[a:a+3]=xyz
        else:m.body_pos[b]=xyz
    def unload_wheels(self,count):
        names=['R10_cart_wheel_front_'+side for side in ('left','right')][:count]
        for name in names:self.e.model.body_pos[self.e.model.body(name).id,2]+=.02
        return names
    def tilt_cart(self):
        m,d=self.e.model,self.e.data
        a=int(m.jnt_qposadr[int(m.body_jntadr[m.body('R10_shopping_cart').id])])
        # Thirty-degree body tilt, retaining the original heading and height.
        d.qpos[a+3:a+7]=[0.,-np.sin(np.pi/12),0.,np.cos(np.pi/12)]
    def loaded_cart_pose(self,x,y=1.5,z=0.,yaw_error=0.):
        self.cart_x=x;self.pose('R10_shopping_cart',[x,y,z])
        m,d=self.e.model,self.e.data
        a=int(m.jnt_qposadr[int(m.body_jntadr[m.body('R10_shopping_cart').id])])
        yaw=np.pi+yaw_error
        d.qpos[a+3:a+7]=[np.cos(yaw/2),0.,0.,np.sin(yaw/2)]
        rotation=np.array([[np.cos(yaw),-np.sin(yaw),0.],
                           [np.sin(yaw),np.cos(yaw),0.],[0.,0.,1.]])
        origin=np.array([x,y,z])
        self.pose('g1_right_hand_palm_link',origin+rotation@np.array([-.40,0.,.91]))
        for name,local_y in [('R20',.14),('R23',-.14)]:
            self.pose(name,origin+rotation@np.array([0.,local_y,.5499]))
    def tick(self,n=1):
        for _ in range(n):
            self.time+=.01;self.e.data.time=self.time;self.e.data.qvel[:]=0
            m,d=self.e.model,self.e.data
            j=int(m.body_jntadr[m.body('R10_shopping_cart').id])
            a=int(m.jnt_dofadr[j]);d.qvel[a:a+6]=self.cart_velocity
            for name,velocity in self.box_velocities.items():
                j=int(m.body_jntadr[m.body(name).id]);a=int(m.jnt_dofadr[j])
                d.qvel[a:a+6]=velocity
            mujoco.mj_forward(self.e.model,self.e.data)
            if self.source_hook is not None:self.source_hook()
            before=self.e.data.qpos.copy();self.o.capture_step();out=self.o.observe()
            np.testing.assert_array_equal(before,self.e.data.qpos)
            json.dumps(out,allow_nan=False)
        return out
    def push(self, checkpoints=(3.18,), follow_cargo=True, wait_ticks=0, arrival_speed=0.):
        self.pose('g1_right_hand_palm_link',[self.cart_x+.40,1.5,.91])
        out=self.tick(20)
        assert self.o._completed.get('R10-01'),self.o._r10_cart.evidence
        for target in checkpoints:
            samples=int(round(abs(target-self.cart_x)/.01))+1
            for x in np.linspace(self.cart_x,target,samples)[1:]:
                self.cart_x=x;self.pose('R10_shopping_cart',[x,1.5,0])
                if abs(x-3.18)<=.13 and arrival_speed:self.cart_velocity[0]=-arrival_speed
                self.pose('g1_right_hand_palm_link',[x+.40,1.5,.91])
                if follow_cargo:
                    for name,y in [('R20',1.36),('R23',1.64)]:self.pose(name,[x,y,.5499])
                out=self.tick()
        if wait_ticks:out=self.tick(wait_ticks)
        assert self.o._completed.get('R10-02'),out
        return out
    def push_via_lateral_detour(self):
        self.tick(20)
        current=self.e.data.xpos[self.e.model.body('R10_shopping_cart').id,:2].copy()
        for target in ([4.38,1.72],[4.08,1.72],[3.48,1.5]):
            target=np.asarray(target)
            samples=int(np.ceil(np.max(np.abs(target-current))/.01))+1
            for x,y in np.linspace(current,target,samples)[1:]:
                self.loaded_cart_pose(x,y);self.tick()
            current=target
        return self.push()
    def acquire(self,name,y,x_offset=.055):
        self.pose(name,[self.cart_x,y,.84]);self.pose('g1_right_hand_palm_link',[self.cart_x+x_offset,y,.95])
        return self.tick(20)
    def acquire_both(self,stacked=False):
        if stacked:
            self.pose('R20',[self.cart_x,1.5,.84])
            self.pose('R23',[self.cart_x,1.5,1.0599])
            self.pose('g1_right_hand_palm_link',[self.cart_x+.055,1.5,.95])
            self.pose('g1_left_hand_palm_link',[8,8,1])
        else:
            for name,y in [('R20',1.36),('R23',1.64)]:self.pose(name,[self.cart_x,y,.84])
            self.pose('g1_right_hand_palm_link',[self.cart_x+.055,1.36,.95])
            self.pose('g1_left_hand_palm_link',[self.cart_x+.055,1.64,.95])
        return self.tick(75)
    def place(self,name,y,x=2.35,ticks=125):
        self.pose(name,[x,y,.9099]);self.pose('g1_right_hand_palm_link',[8,8,1])
        return self.tick(ticks)


class R10CartChecks(unittest.TestCase):
    def test_reported_checkout_bounds_on_real_top_allow_both_unload_orders(self):
        from humanoidbench.execution.evaluator import Evaluator
        from humanoidbench.execution.geometry import Geometry
        for order in [('R20','R23'),('R23','R20')]:
            with self.subTest(order=order):
                f=reported_checkout_fixture();ev=Evaluator(f.e,Geometry(f.e));ev.register(f.e.task['objects'])
                stage={'kind':'push','object':'R10_shopping_cart'}
                context={'goal':np.array([3.18,1.5]),'start_center':ev.g.center('R10_shopping_cart')}
                results=[];f.source_hook=lambda:results.append(ev.check(stage,context))
                f.push()
                table=f.e.model.geom('retail_c252').id
                np.testing.assert_allclose(f.o.geometry.geom_bounds(table),[[.68,1.08,.86],[2.72,1.92,.91]],atol=1e-12)
                for name in order:
                    case=REPORTED_CHECKOUT_BOXES[name]
                    stage={'kind':'grasp','object':name,'hand':'right'};context={}
                    f.acquire(name,1.36 if name=='R20' else 1.64,x_offset=case['grip_offset'])
                    self.assertTrue(results[-1][0],results[-1])
                    stage={'kind':'place','object':name,'destination':'R01','mode':'surface'}
                    out=f.place(name,case['y'],x=case['x'])
                    lo,hi=f.o.geometry.bounds(name)
                    np.testing.assert_allclose([lo[0],hi[0]],[case['lo'],case['hi']],atol=1e-12)
                    self.assertFalse(f.o._placement(name,'R01','surface')[0],
                                     'Generic placement retains the old authored-region restriction')
                    contacts=[c for c in f.o._contact_snapshot[name]['support_contacts']
                              if c.get('support_geom_id')==table and c['normal_on_object_z']>=.30]
                    self.assertGreaterEqual(sum(c['force_on_object_world_n'][2] for c in contacts),.05)
                    self.assertTrue(all(abs(c['position'][2]-.91)<.001 for c in contacts))
                    phase=out['phases']['R10-04' if name=='R20' else 'R10-06']
                    self.assertTrue(phase['complete'])
                    placement=phase['evidence']['placement']
                    self.assertEqual(placement['placement_basis'],'actual_checkout_tabletop_support')
                    self.assertFalse(placement['placement_region_required'])
                    self.assertTrue(placement['partial_overhang_allowed'])
                    self.assertTrue(results[-1][0],results[-1])
                stage={'kind':'cargo','object':order[-1],'destination':'R01','mode':'surface'}
                out=f.tick()
                self.assertTrue(out['terminal'],out)
                self.assertTrue(results[-1][0],results[-1])
                self.assertFalse(out['fatal_events'],out['fatal_events'])
    def test_real_checkout_support_outside_old_region_cannot_bypass_push(self):
        from humanoidbench.execution.evaluator import Evaluator
        from humanoidbench.execution.geometry import Geometry
        f=reported_checkout_fixture();ev=Evaluator(f.e,Geometry(f.e));ev.register(f.e.task['objects'])
        stage={'kind':'grasp','object':'R20','hand':'right'};context={}
        results=[];f.source_hook=lambda:results.append(ev.check(stage,context))
        for name in ('R20','R23'):
            case=REPORTED_CHECKOUT_BOXES[name]
            stage={'kind':'grasp','object':name,'hand':'right'}
            f.acquire(name,1.36 if name=='R20' else 1.64,x_offset=case['grip_offset'])
            stage={'kind':'place','object':name,'destination':'R01','mode':'surface'}
            out=f.place(name,case['y'],x=case['x'])
            self.assertTrue(results[-1][0],results[-1])
        self.assertTrue(out['phases']['R10-04']['complete'])
        self.assertTrue(out['phases']['R10-06']['complete'])
        self.assertFalse(out['phases']['R10-02']['complete'])
        self.assertFalse(out['terminal'])
        stage={'kind':'cargo','object':'R23','destination':'R01','mode':'surface'}
        out=f.tick(120)
        self.assertFalse(results[-1][0],results[-1])
        self.assertFalse(out['terminal'])
    def test_checkout_accepts_only_released_stable_actual_top_support(self):
        from humanoidbench.execution.evaluator import Evaluator
        from humanoidbench.execution.geometry import Geometry
        cases={
            'wrong_table':([.2,1.5,.9099],None),
            'wrong_geom_same_checkout_body':([1.7,2.3,.9099],None),
            'table_sidewall_friction':([2.7738,1.5,.68],None),
            'floor':([2.1207,1.3,-.0001],None),
            'cart_basket':([3.18,1.36,.5499],None),
            'hover_above_table':([2.1207,1.3,.94],None),
            'hand_held_on_table':([2.1207,1.3,.9099],None),
            'linear_speed_above_limit':([2.1207,1.3,.9099],[.09,0.,0.,0.,0.,0.]),
            'angular_speed_above_limit':([2.1207,1.3,.9099],[0.,0.,0.,0.,0.,.26]),
        }
        for label,(position,velocity) in cases.items():
            with self.subTest(case=label):
                f=reported_checkout_fixture();ev=Evaluator(f.e,Geometry(f.e));ev.register(f.e.task['objects'])
                stage={'kind':'push','object':'R10_shopping_cart'}
                context={'goal':np.array([3.18,1.5]),'start_center':ev.g.center('R10_shopping_cart')}
                results=[];f.source_hook=lambda:results.append(ev.check(stage,context))
                f.push();stage={'kind':'grasp','object':'R20','hand':'right'};context={}
                f.acquire('R20',1.36,x_offset=REPORTED_CHECKOUT_BOXES['R20']['grip_offset'])
                self.assertTrue(results[-1][0],results[-1])
                f.pose('R20',position);f.pose('g1_right_hand_palm_link',[8,8,1])
                if label=='hand_held_on_table':
                    f.pose('g1_right_hand_palm_link',[position[0]+.0728,position[1],position[2]+.11])
                if velocity is not None:f.box_velocities['R20']=velocity
                stage={'kind':'place','object':'R20','destination':'R01','mode':'surface'}
                out=f.tick(110)
                contacts=f.o._contact_snapshot['R20']
                if label=='hand_held_on_table':self.assertTrue(contacts['hands'])
                if label=='table_sidewall_friction':
                    table=f.e.model.geom('retail_c252').id
                    # Real solved lateral contact can carry upward friction;
                    # it must never count as a tabletop landing.
                    ids=set(f.o.geometry.ids('R20'));friction_up=0.;side_contacts=0
                    for i,c in enumerate(f.e.data.contact):
                        pair=(int(c.geom1),int(c.geom2))
                        side=0 if pair[0] in ids else 1 if pair[1] in ids else None
                        if side is None or pair[1-side]!=table:continue
                        side_contacts+=1;force=np.zeros(6)
                        mujoco.mj_contactForce(f.e.model,f.e.data,i,force)
                        sign=-1 if side==0 else 1
                        self.assertAlmostEqual(sign*float(c.frame[2]),0.)
                        friction_up+=max(0.,sign*float((c.frame.reshape(3,3).T@force[:3])[2]))
                    self.assertGreater(side_contacts,0)
                    self.assertGreater(friction_up,.05)
                self.assertFalse(out['phases']['R10-04']['complete'],out)
                self.assertFalse(out['terminal'])
                self.assertFalse(results[-1][0],results[-1])
    def test_reported_outside_region_box_still_needs_one_second_release(self):
        f=reported_checkout_fixture();f.push()
        for name in ('R20','R23'):
            case=REPORTED_CHECKOUT_BOXES[name]
            f.acquire(name,1.36 if name=='R20' else 1.64,x_offset=case['grip_offset'])
            out=f.place(name,case['y'],x=case['x'],ticks=99 if name=='R23' else 125)
        self.assertFalse(out['phases']['R10-06']['complete'])
        self.assertFalse(out['terminal'])
        out=f.tick(3)
        self.assertTrue(out['phases']['R10-06']['complete'])
        self.assertTrue(out['terminal'],out)
    def test_loaded_push_and_each_permitted_unload_order(self):
        for order in [('R20','R23'),('R23','R20')]:
            f=Fixture();f.push()
            self.assertTrue(f.o._r10_cart.legal_arrival)
            for i,name in enumerate(order):
                f.acquire(name,1.36 if name=='R20' else 1.64)
                self.assertTrue(f.o._completed.get('R10-03' if name=='R20' else 'R10-05'))
                out=f.place(name,1.3 if i==0 else 1.7)
            self.assertTrue(out['terminal'],out)
            self.assertTrue(all(p['complete'] for p in out['phases'].values()))
            self.assertTrue(out['constraints_ok'])
    def test_backward_corrections_allow_docking_and_each_unload_order(self):
        for order in [('R20','R23'),('R23','R20')]:
            with self.subTest(order=order):
                f=Fixture();out=f.push(BACKWARD_CORRECTION_CHECKPOINTS)
                # Three backward corrections total .81 m, well beyond the old
                # .12 m limit; the loaded cart still completes the full push.
                self.assertGreater(f.o._r10_cart.backward_path,.80)
                self.assertAlmostEqual(f.o._r10_cart.evidence['forward_progress_m'],1.50)
                self.assertTrue(f.o._r10_cart.legal_arrival)
                self.assertTrue(all(out['phases'][f'R10-{i:02d}']['complete'] for i in range(1,3)))
                self.assertFalse(out['fatal_events'],out['fatal_events'])
                for i,name in enumerate(order):
                    f.acquire(name,1.36 if name=='R20' else 1.64)
                    out=f.place(name,1.3 if i==0 else 1.7)
                self.assertTrue(out['terminal'],out)
                self.assertTrue(all(p['complete'] for p in out['phases'].values()))
                self.assertTrue(out['constraints_ok'])
                self.assertFalse(out['fatal_events'],out['fatal_events'])
    def test_early_acquire_and_checkout_before_cart_only_push_is_allowed(self):
        from humanoidbench.execution.evaluator import Evaluator
        from humanoidbench.execution.geometry import Geometry
        for order in [('R20','R23'),('R23','R20')]:
            with self.subTest(order=order):
                f=Fixture();ev=Evaluator(f.e,Geometry(f.e));ev.register(f.e.task['objects'])
                stage={'kind':'grasp','object':order[0],'hand':'right'};context={}
                results=[];f.source_hook=lambda:results.append(ev.check(stage,context))
                for i,name in enumerate(order):
                    stage={'kind':'grasp','object':name,'hand':'right'}
                    out=f.acquire(name,1.36 if name=='R20' else 1.64)
                    self.assertTrue(f.o._completed.get('R10-03' if name=='R20' else 'R10-05'))
                    self.assertTrue(results[-1][0],results[-1])
                    stage={'kind':'place','object':name,'destination':'R01','mode':'surface'}
                    out=f.place(name,1.3 if i==0 else 1.7)
                    self.assertTrue(results[-1][0],results[-1])
                self.assertFalse(out['terminal'])
                positions={n:f.e.data.xpos[f.e.model.body(n).id].copy() for n in ('R20','R23')}
                stage={'kind':'push','object':'R10_shopping_cart'}
                context={'goal':np.array([3.18,1.5]),'start_center':ev.g.center('R10_shopping_cart')}
                out=f.push(follow_cargo=False)
                self.assertTrue(results[-1][0],results[-1])
                for name,p in positions.items():np.testing.assert_allclose(f.e.data.xpos[f.e.model.body(name).id],p,atol=1e-12,rtol=0)
                stage={'kind':'cargo','object':order[-1],'destination':'R01','mode':'surface'}
                out=f.tick(120)
                self.assertTrue(results[-1][0],results[-1])
                self.assertTrue(out['terminal'],out)
                self.assertTrue(all(p['complete'] for p in out['phases'].values()))
                self.assertFalse(out['fatal_events'],out['fatal_events'])
                self.assertFalse(ev._r10_cart.violations,ev._r10_cart.violations)
    def test_fast_arrival_without_stop_allows_both_unload_orders(self):
        from humanoidbench.execution.evaluator import Evaluator
        from humanoidbench.execution.geometry import Geometry
        for order in [('R20','R23'),('R23','R20')]:
            with self.subTest(order=order):
                f=Fixture();ev=Evaluator(f.e,Geometry(f.e));ev.register(f.e.task['objects'])
                stage={'kind':'push','object':'R10_shopping_cart'}
                context={'goal':np.array([3.18,1.5]),'start_center':ev.g.center('R10_shopping_cart')}
                results=[];f.source_hook=lambda:results.append(ev.check(stage,context))
                # Establish solved hand contact at the start, then enter the
                # dock at 1 m/s: one centimetre per 10 ms sample. The static
                # fixture hand releases during the final permitted contact gap.
                # There are no post-push waiting ticks or cart stop hold.
                out=f.push(wait_ticks=0,arrival_speed=1.)
                self.assertEqual(len(out['phases']),6)
                self.assertTrue(all(out['phases'][f'R10-{i:02d}']['complete'] for i in (1,2)))
                self.assertTrue(f.o._r10_cart.legal_arrival)
                self.assertGreater(f.o._r10_cart.evidence['linear_speed_mps'],.99)
                self.assertFalse(f.o._r10_cart.evidence['stop_required'])
                self.assertEqual(f.o._r10_cart.evidence['cart_stop_policy'],'not_required')
                self.assertTrue(results[-1][0],results[-1])
                self.assertTrue(ev._r10_cart.arrived)
                self.assertTrue(results[-1][1]['r10_cart_protocol']['legal_arrival_observed'])
                # Legal arrival is historical. Leave the dock immediately and
                # retain a nonzero cart velocity throughout both box transfers.
                f.loaded_cart_pose(3.78);f.cart_velocity[0]=1.;out=f.tick()
                self.assertGreater(f.o._r10_cart.evidence['target_distance_m'],.5)
                for i,name in enumerate(order):
                    stage={'kind':'grasp','object':name,'hand':'right'};context={}
                    f.acquire(name,1.36 if name=='R20' else 1.64)
                    self.assertTrue(results[-1][0],results[-1])
                    stage={'kind':'place','object':name,'destination':'R01','mode':'surface'}
                    out=f.place(name,1.3 if i==0 else 1.7)
                    self.assertTrue(results[-1][0],results[-1])
                stage={'kind':'cargo','object':order[-1],'destination':'R01','mode':'surface'}
                out=f.tick()
                self.assertTrue(results[-1][0],results[-1])
                self.assertTrue(out['terminal'],out)
                self.assertTrue(all(p['complete'] for p in out['phases'].values()))
                self.assertFalse(out['fatal_events'],out['fatal_events'])
                self.assertFalse(ev._r10_cart.violations,ev._r10_cart.violations)
    def test_push_stopping_short_of_dock_cannot_finish_after_both_boxes_placed(self):
        from humanoidbench.execution.evaluator import Evaluator
        from humanoidbench.execution.geometry import Geometry
        f=Fixture();ev=Evaluator(f.e,Geometry(f.e));ev.register(f.e.task['objects'])
        stage={'kind':'push','object':'R10_shopping_cart'}
        context={'goal':np.array([3.18,1.5]),'start_center':ev.g.center('R10_shopping_cart')}
        results=[];f.source_hook=lambda:results.append(ev.check(stage,context))
        f.tick(20)
        for x in np.linspace(4.68,3.50,119)[1:]:f.loaded_cart_pose(x);out=f.tick()
        self.assertGreater(f.o._r10_cart.evidence['target_distance_m'],.30)
        self.assertFalse(out['phases']['R10-02']['complete'])
        self.assertFalse(results[-1][0])
        self.assertFalse(ev._r10_cart.arrived)
        for i,name in enumerate(('R20','R23')):
            stage={'kind':'grasp','object':name,'hand':'right'};context={}
            f.acquire(name,1.36 if name=='R20' else 1.64)
            stage={'kind':'place','object':name,'destination':'R01','mode':'surface'}
            out=f.place(name,1.3 if i==0 else 1.7)
        stage={'kind':'cargo','object':'R23','destination':'R01','mode':'surface'}
        out=f.tick(120)
        self.assertFalse(out['terminal'])
        self.assertFalse(f.o._r10_cart.legal_arrival)
        self.assertFalse(results[-1][0])
    def test_box_checkout_release_still_requires_one_second(self):
        from humanoidbench.execution.evaluator import Evaluator
        from humanoidbench.execution.geometry import Geometry
        f=Fixture();ev=Evaluator(f.e,Geometry(f.e));ev.register(f.e.task['objects'])
        stage={'kind':'push','object':'R10_shopping_cart'}
        context={'goal':np.array([3.18,1.5]),'start_center':ev.g.center('R10_shopping_cart')}
        results=[];f.source_hook=lambda:results.append(ev.check(stage,context))
        f.push(wait_ticks=0,arrival_speed=1.)
        stage={'kind':'grasp','object':'R20','hand':'right'};context={}
        f.acquire('R20',1.36)
        stage={'kind':'place','object':'R20','destination':'R01','mode':'surface'}
        f.place('R20',1.3)
        stage={'kind':'grasp','object':'R23','hand':'right'};context={}
        f.acquire('R23',1.64)
        stage={'kind':'cargo','object':'R23','destination':'R01','mode':'surface'}
        f.pose('R23',[2.35,1.7,.9099]);f.pose('g1_right_hand_palm_link',[8,8,1])
        out=f.tick(99)
        self.assertFalse(out['phases']['R10-06']['complete'])
        self.assertFalse(out['terminal'])
        # Evaluator.check is an instantaneous predicate. The source executor
        # applies its required_stable_seconds separately; runtime holds are
        # measured above and must remain below one second here.
        self.assertTrue(results[-1][0],results[-1])
        out=f.tick(3)
        self.assertTrue(out['phases']['R10-06']['complete'])
        self.assertTrue(out['terminal'],out)
        self.assertTrue(results[-1][0],results[-1])
    def test_final_arrangement_without_push_has_no_success(self):
        f=Fixture();f.pose('R10_shopping_cart',[3.18,1.5,0]);f.pose('g1_right_hand_palm_link',[8,8,1])
        f.pose('R20',[2.35,1.3,.9099]);f.pose('R23',[2.35,1.7,.9099]);out=f.tick(200)
        self.assertFalse(out['terminal'])
        self.assertFalse(out['phases']['R10-02']['complete'])
    def test_scoring_started_at_dock_cannot_invent_start_history(self):
        f=Fixture()
        f.pose('R10_shopping_cart',[3.18,1.5,0]);f.pose('R20',[3.18,1.36,.5499]);f.pose('R23',[3.18,1.64,.5499])
        f.pose('g1_right_hand_palm_link',[3.58,1.5,.91]);mujoco.mj_forward(f.e.model,f.e.data)
        f.o=SceneScoringObserver(f.e,dict(sample_hz=100)).start();out=f.tick(150)
        self.assertFalse(out['terminal'])
        self.assertFalse(out['phases']['R10-02']['complete'])
        self.assertTrue(any(u['code']=='r10_cart_start' for u in out['unavailable']))
    def test_partial_wheel_unloading_allows_complete_task(self):
        for count,order in [(1,('R20','R23')),(2,('R23','R20'))]:
            with self.subTest(unloaded_wheels=count):
                f=Fixture();unloaded=f.unload_wheels(count)
                out=f.tick(75)  # Longer than the old .12 s gap + .25 s grace.
                evidence=f.o._r10_cart.evidence
                for name in unloaded:self.assertEqual(evidence['wheel_ground_support_forces_n'][name],0.)
                self.assertTrue(evidence['ground_supported'],evidence)
                self.assertFalse(out['fatal_events'],out['fatal_events'])
                f.push()
                for i,name in enumerate(order):
                    f.acquire(name,1.36 if name=='R20' else 1.64)
                    out=f.place(name,1.3 if i==0 else 1.7)
                self.assertTrue(out['terminal'],out)
                self.assertTrue(all(p['complete'] for p in out['phases'].values()))
                self.assertTrue(out['constraints_ok'])
                self.assertFalse(out['fatal_events'],out['fatal_events'])
                for name in unloaded:self.assertEqual(f.o._r10_cart.evidence['wheel_ground_support_forces_n'][name],0.)
    def test_reported_three_wheel_load_snapshot_is_supported(self):
        f=Fixture();f.tick(20)
        contacts=copy.deepcopy(f.o._contact_snapshot)
        # Explicit measurement-input regression, not a replay or a new solved
        # trajectory: replace only cart wheel-support readings with the actual
        # failure snapshot, retaining genuine fixture cargo/hand contacts.
        contacts['R10_shopping_cart']['support_contacts']=[
            dict(body='Architecture',object_body_id=f.e.model.body(name).id,
                 normal_on_object_z=1.,position=[4.68,1.5,0.],
                 force_on_object_world_n=[0.,0.,force])
            for name,force in REPORTED_WHEEL_LOADS.items()]
        for _ in range(75):f.o._r10_cart.capture(contacts,.01)
        evidence=f.o._r10_cart.evidence
        self.assertEqual(evidence['wheel_ground_support_forces_n'],REPORTED_WHEEL_LOADS)
        self.assertAlmostEqual(evidence['wheel_ground_support_force_n'],59.201626762482846)
        self.assertTrue(evidence['ground_supported'],evidence)
        self.assertTrue(f.o.constraints_ok)
        self.assertFalse(f.o.events,f.o.events)
    def test_weak_wheel_contacts_are_aggregated_before_contact_thresholds(self):
        from humanoidbench.execution.evaluator import Evaluator
        from humanoidbench.execution.geometry import Geometry
        from unittest.mock import patch
        f=Fixture();f.tick(20)
        contacts=copy.deepcopy(f.o._contact_snapshot)
        contacts['R10_shopping_cart']['support_contacts']=[
            dict(body='Architecture',object_body_id=f.e.model.body(name).id,
                 normal_on_object_z=1.,position=[4.68,1.5,0.],
                 force_on_object_world_n=[0.,0.,.02])
            for name in REPORTED_WHEEL_LOADS]
        f.o._r10_cart.capture(contacts,.01)
        self.assertAlmostEqual(f.o._r10_cart.evidence['wheel_ground_support_force_n'],.08)
        self.assertTrue(f.o._r10_cart.evidence['ground_supported'])
        ev=Evaluator(f.e,Geometry(f.e));ev.register(f.e.task['objects'])
        actual_force=mujoco.mj_contactForce
        def weak_wheel_force(model,data,index,result):
            actual_force(model,data,index,result)
            pair=data.contact[index].geom
            if min(pair)<0:return
            names=[model.body(int(model.geom_bodyid[gid])).name for gid in pair]
            if ('Architecture' in names
                    and any(name.startswith('R10_cart_wheel_') for name in names)):
                # Explicit readout stub: preserve real solved contact identity
                # and normal, but make each .02 N (combined .08 N >= .05 N).
                result[:]=0.;result[0]=.02
        stage={'kind':'push','object':'R10_shopping_cart'}
        context={'goal':np.array([3.18,1.5]),'start_center':ev.g.center('R10_shopping_cart')}
        with patch.object(mujoco,'mj_contactForce',side_effect=weak_wheel_force):ev.check(stage,context)
        self.assertAlmostEqual(ev._r10_cart.evidence['wheel_ground_support_force_n'],.08)
        self.assertTrue(ev._r10_cart.evidence['grounded'],ev._r10_cart.evidence)
    def test_no_wheel_support_alone_is_not_carry_or_legal_docking(self):
        from humanoidbench.execution.evaluator import Evaluator
        from humanoidbench.execution.geometry import Geometry
        f=Fixture();ev=Evaluator(f.e,Geometry(f.e));ev.register(f.e.task['objects'])
        stage={'kind':'push','object':'R10_shopping_cart'}
        context={'goal':np.array([3.18,1.5]),'start_center':ev.g.center('R10_shopping_cart')}
        results=[];f.source_hook=lambda:results.append(ev.check(stage,context))
        for end in ('front','rear'):
            for side in ('left','right'):
                f.e.model.body_pos[f.e.model.body(f'R10_cart_wheel_{end}_{side}').id,2]+=.02
        out=f.tick(75)
        self.assertFalse(f.o._r10_cart.evidence['ground_supported'])
        self.assertGreater(f.o._r10_cart.evidence['unsupported_seconds'],.37)
        self.assertFalse(out['fatal_events'],out['fatal_events'])
        self.assertTrue(out['constraints_ok'])
        self.assertFalse(out['phases']['R10-02']['complete'])
        self.assertFalse(ev._r10_cart.evidence['grounded'])
        self.assertFalse(ev._r10_cart.violations,ev._r10_cart.violations)
        self.assertFalse(results[-1][0])
    def test_brief_handle_touch_and_slide_cannot_establish_push_control(self):
        from humanoidbench.execution.evaluator import Evaluator
        from humanoidbench.execution.geometry import Geometry
        f=Fixture();ev=Evaluator(f.e,Geometry(f.e));ev.register(f.e.task['objects'])
        stage={'kind':'push','object':'R10_shopping_cart'}
        context={'goal':np.array([3.18,1.5]),'start_center':ev.g.center('R10_shopping_cart')}
        results=[];f.source_hook=lambda:results.append(ev.check(stage,context))
        f.tick(2);f.pose('g1_right_hand_palm_link',[8,8,1])
        f.pose('R10_shopping_cart',[3.18,1.5,0]);f.pose('R20',[3.18,1.36,.5499]);f.pose('R23',[3.18,1.64,.5499])
        out=f.tick(150)
        self.assertFalse(out['phases']['R10-01']['complete'])
        self.assertFalse(out['phases']['R10-02']['complete'])
        self.assertFalse(results[-1][0])
    def test_cart_lift_then_return_does_not_block_task(self):
        f=Fixture();f.tick(20)
        f.pose('R10_shopping_cart',[4.68,1.5,.10]);out=f.tick(75)
        self.assertFalse(out['fatal_events'],out['fatal_events'])
        f.loaded_cart_pose(4.68);f.push()
        for i,name in enumerate(('R20','R23')):
            f.acquire(name,1.36 if name=='R20' else 1.64)
            out=f.place(name,1.3 if i==0 else 1.7)
        self.assertTrue(out['terminal'],out)
        self.assertGreater(f.o._r10_cart.max_lift,.09)
        self.assertFalse(out['fatal_events'],out['fatal_events'])
    def test_body_lift_or_tilt_then_return_allows_runtime_and_source_completion(self):
        from humanoidbench.execution.evaluator import Evaluator
        from humanoidbench.execution.geometry import Geometry
        for motion in ('lift','tilt'):
            with self.subTest(motion=motion):
                f=Fixture();ev=Evaluator(f.e,Geometry(f.e));ev.register(f.e.task['objects'])
                stage={'kind':'push','object':'R10_shopping_cart'}
                context={'goal':np.array([3.18,1.5]),'start_center':ev.g.center('R10_shopping_cart')}
                results=[];f.source_hook=lambda:results.append(ev.check(stage,context))
                f.tick(20)
                if motion=='lift':f.pose('R10_shopping_cart',[4.68,1.5,.10])
                else:f.tilt_cart()
                out=f.tick(75)
                self.assertFalse(out['fatal_events'],out['fatal_events'])
                self.assertFalse(ev._r10_cart.violations,ev._r10_cart.violations)
                f.loaded_cart_pose(4.68);out=f.push()
                self.assertTrue(results[-1][0],results[-1])
                for i,name in enumerate(('R20','R23')):
                    stage={'kind':'grasp','object':name,'hand':'right'};context={}
                    f.acquire(name,1.36 if name=='R20' else 1.64)
                    self.assertTrue(results[-1][0],results[-1])
                    stage={'kind':'place','object':name,'destination':'R01','mode':'surface'}
                    out=f.place(name,1.3 if i==0 else 1.7)
                    self.assertTrue(results[-1][0],results[-1])
                stage={'kind':'cargo','object':'R23','destination':'R01','mode':'surface'}
                out=f.tick(120)
                self.assertTrue(results[-1][0],results[-1])
                self.assertTrue(out['terminal'],out)
                self.assertTrue(all(p['complete'] for p in out['phases'].values()))
                self.assertFalse(out['fatal_events'],out['fatal_events'])
                self.assertFalse(ev._r10_cart.violations,ev._r10_cart.violations)
    def test_lateral_detour_allows_runtime_source_docking_and_both_unload_orders(self):
        from humanoidbench.execution.evaluator import Evaluator
        from humanoidbench.execution.geometry import Geometry
        for order in [('R20','R23'),('R23','R20')]:
            with self.subTest(order=order):
                f=Fixture();ev=Evaluator(f.e,Geometry(f.e));ev.register(f.e.task['objects'])
                stage={'kind':'push','object':'R10_shopping_cart'}
                context={'goal':np.array([3.18,1.5]),'start_center':ev.g.center('R10_shopping_cart')}
                results=[];f.source_hook=lambda:results.append(ev.check(stage,context))
                out=f.push_via_lateral_detour()
                self.assertGreater(f.o._r10_cart.max_lateral,.21)
                self.assertGreater(ev._r10_cart.max_lateral,.21)
                self.assertTrue(f.o._r10_cart.legal_arrival)
                self.assertTrue(results[-1][0],results[-1])
                self.assertFalse(out['fatal_events'],out['fatal_events'])
                self.assertFalse(ev._r10_cart.violations,ev._r10_cart.violations)
                for i,name in enumerate(order):
                    stage={'kind':'grasp','object':name,'hand':'right'};context={}
                    f.acquire(name,1.36 if name=='R20' else 1.64)
                    self.assertTrue(results[-1][0],results[-1])
                    stage={'kind':'place','object':name,'destination':'R01','mode':'surface'}
                    out=f.place(name,1.3 if i==0 else 1.7)
                    self.assertTrue(results[-1][0],results[-1])
                stage={'kind':'cargo','object':order[-1],'destination':'R01','mode':'surface'}
                out=f.tick(120)
                self.assertTrue(results[-1][0],results[-1])
                self.assertTrue(out['terminal'],out)
                self.assertTrue(all(p['complete'] for p in out['phases'].values()))
                self.assertTrue(out['constraints_ok'])
                self.assertFalse(out['fatal_events'],out['fatal_events'])
                self.assertFalse(ev._r10_cart.violations,ev._r10_cart.violations)
    def test_reported_lateral_offset_is_valid_docking(self):
        from humanoidbench.execution.evaluator import Evaluator
        from humanoidbench.execution.geometry import Geometry
        f=Fixture();ev=Evaluator(f.e,Geometry(f.e));ev.register(f.e.task['objects'])
        stage={'kind':'push','object':'R10_shopping_cart'}
        context={'goal':np.array([3.18,1.5]),'start_center':ev.g.center('R10_shopping_cart')}
        results=[];f.source_hook=lambda:results.append(ev.check(stage,context))
        f.tick(20)
        # Reproduce the measured pose from immutable episode f7c3b2a196fc4988b1b0404a74409af3.
        # Contacts are solved anew by this fixture; this is not an episode replay.
        f.loaded_cart_pose(3.09451903509405,1.6525729137828407,-.0020209878,.18460287965282035)
        out=f.tick(75)
        evidence=f.o._r10_cart.evidence
        self.assertAlmostEqual(evidence['lateral_deviation_m'],.1525729137828407)
        self.assertAlmostEqual(evidence['heading_error_rad'],.18460287965282035)
        self.assertLess(evidence['target_distance_m'],evidence['dock_radius_m'])
        self.assertFalse(out['fatal_events'],out['fatal_events'])
        self.assertTrue(out['constraints_ok'])
        self.assertTrue(out['phases']['R10-02']['complete'])
        self.assertTrue(f.o._r10_cart.legal_arrival)
        self.assertFalse(out['terminal'])
        self.assertTrue(results[-1][0])
        self.assertTrue(ev._r10_cart.arrived)
        self.assertFalse(ev._r10_cart.violations,ev._r10_cart.violations)
    def test_dock_tolerance_runtime_and_source_agree_inside_and_outside(self):
        from humanoidbench.execution.evaluator import Evaluator
        from humanoidbench.execution.geometry import Geometry
        # The reported closest pose is an immutable measurement input. Other
        # cases bracket both lateral and forward boundaries by one millimetre.
        # Every case solves fresh contacts; this is not a historical rollout.
        cases = [
            ('reported_closest', 3.1807836, 1.655222, True),
            ('latest_reported_closest', 3.32422145, 1.66402117, True),
            ('lateral_inside', 3.18, 1.799, True),
            ('lateral_outside', 3.18, 1.801, False),
            ('forward_inside', 3.479, 1.5, True),
            ('forward_outside', 3.481, 1.5, False),
        ]
        for name, x, y, accepted in cases:
            with self.subTest(name=name):
                f=Fixture();ev=Evaluator(f.e,Geometry(f.e));ev.register(f.e.task['objects'])
                stage={'kind':'push','object':'R10_shopping_cart'}
                context={'goal':np.array([3.18,1.5]),'start_center':ev.g.center('R10_shopping_cart')}
                results=[];f.source_hook=lambda:results.append(ev.check(stage,context))
                f.tick(20);f.loaded_cart_pose(x,y);out=f.tick(20)
                self.assertEqual(out['phases']['R10-02']['complete'],accepted)
                self.assertEqual(f.o._r10_cart.legal_arrival,accepted)
                self.assertEqual(results[-1][0],accepted)
                self.assertEqual(ev._r10_cart.arrived,accepted)
                self.assertFalse(out['fatal_events'],out['fatal_events'])
                self.assertFalse(ev._r10_cart.violations,ev._r10_cart.violations)
    def test_reported_dock_offset_both_unload_orders_reach_success(self):
        from itertools import product
        from g1_task_scoring import TaskScorer
        from humanoidbench.execution.evaluator import Evaluator
        from humanoidbench.execution.geometry import Geometry
        for order,pose in product([('R20','R23'),('R23','R20')],
                                  [(3.1807836,1.655222),(3.32422145,1.66402117)]):
            with self.subTest(order=order,pose=pose):
                f=Fixture();ev=Evaluator(f.e,Geometry(f.e));ev.register(f.e.task['objects'])
                scorer=TaskScorer('R10');scorer.start(0.)
                stage={'kind':'push','object':'R10_shopping_cart'}
                context={'goal':np.array([3.18,1.5]),'start_center':ev.g.center('R10_shopping_cart')}
                results=[];f.source_hook=lambda:results.append(ev.check(stage,context))
                f.tick(20);f.loaded_cart_pose(*pose)
                observation=f.tick(20)
                self.assertTrue(observation['phases']['R10-02']['complete'])
                self.assertTrue(results[-1][0],results[-1])
                self.assertFalse(scorer.update(observation)['ready_to_finish'])
                for index,name in enumerate(order):
                    stage={'kind':'grasp','object':name,'hand':'right'};context={}
                    f.acquire(name,1.36 if name=='R20' else 1.64)
                    self.assertTrue(results[-1][0],results[-1])
                    stage={'kind':'place','object':name,'destination':'R01','mode':'surface'}
                    observation=f.place(name,1.3 if index==0 else 1.7)
                    self.assertTrue(results[-1][0],results[-1])
                    snapshot=scorer.update(observation)
                    self.assertEqual(snapshot['ready_to_finish'],index==1)
                stage={'kind':'cargo','object':order[-1],'destination':'R01','mode':'surface'}
                observation=f.tick()
                self.assertTrue(observation['terminal'])
                self.assertTrue(results[-1][0],results[-1])
                self.assertTrue(scorer.finish('completed')['success'])
    def test_heading_over_twelve_degrees_allows_docking_and_both_unload_orders(self):
        from humanoidbench.execution.evaluator import Evaluator
        from humanoidbench.execution.geometry import Geometry
        for order in [('R20','R23'),('R23','R20')]:
            with self.subTest(order=order):
                f=Fixture();ev=Evaluator(f.e,Geometry(f.e));ev.register(f.e.task['objects'])
                stage={'kind':'push','object':'R10_shopping_cart'}
                context={'goal':np.array([3.18,1.5]),'start_center':ev.g.center('R10_shopping_cart')}
                results=[];f.source_hook=lambda:results.append(ev.check(stage,context))
                f.tick(20);f.loaded_cart_pose(4.68,yaw_error=np.deg2rad(20))
                out=f.tick(75)
                self.assertAlmostEqual(f.o._r10_cart.evidence['lateral_deviation_m'],0.)
                self.assertGreater(f.o._r10_cart.evidence['heading_error_rad'],np.deg2rad(12))
                self.assertFalse(out['fatal_events'],out['fatal_events'])
                self.assertFalse(ev._r10_cart.violations,ev._r10_cart.violations)
                f.loaded_cart_pose(4.68);out=f.push()
                # Historical maximum yaw must remain visible without preventing
                # a later legal arrival after the operator corrects the heading.
                self.assertAlmostEqual(f.o._r10_cart.max_yaw,np.deg2rad(20))
                self.assertAlmostEqual(ev._r10_cart.max_yaw,np.deg2rad(20))
                self.assertTrue(results[-1][0],results[-1])
                for i,name in enumerate(order):
                    stage={'kind':'grasp','object':name,'hand':'right'};context={}
                    f.acquire(name,1.36 if name=='R20' else 1.64)
                    self.assertTrue(results[-1][0],results[-1])
                    stage={'kind':'place','object':name,'destination':'R01','mode':'surface'}
                    out=f.place(name,1.3 if i==0 else 1.7)
                    self.assertTrue(results[-1][0],results[-1])
                stage={'kind':'cargo','object':order[-1],'destination':'R01','mode':'surface'}
                out=f.tick(120)
                self.assertTrue(results[-1][0],results[-1])
                self.assertTrue(out['terminal'],out)
                self.assertTrue(all(p['complete'] for p in out['phases'].values()))
                self.assertTrue(out['constraints_ok'])
                self.assertFalse(out['fatal_events'],out['fatal_events'])
                self.assertFalse(ev._r10_cart.violations,ev._r10_cart.violations)
    def test_reported_heading_offset_is_not_failure_or_docking(self):
        from humanoidbench.execution.evaluator import Evaluator
        from humanoidbench.execution.geometry import Geometry
        f=Fixture();ev=Evaluator(f.e,Geometry(f.e));ev.register(f.e.task['objects'])
        stage={'kind':'push','object':'R10_shopping_cart'}
        context={'goal':np.array([3.18,1.5]),'start_center':ev.g.center('R10_shopping_cart')}
        results=[];f.source_hook=lambda:results.append(ev.check(stage,context))
        f.tick(20)
        # Reproduce the latest measured XY/yaw with newly solved fixture
        # contacts; this is a pose-input regression, not a historical replay.
        f.loaded_cart_pose(3.515270469004526,1.5058029485439837,yaw_error=.2700156735364509)
        out=f.tick(75)
        evidence=f.o._r10_cart.evidence
        self.assertAlmostEqual(evidence['heading_error_rad'],.2700156735364509)
        self.assertGreater(evidence['target_distance_m'],evidence['dock_radius_m'])
        self.assertFalse(out['fatal_events'],out['fatal_events'])
        self.assertTrue(out['constraints_ok'])
        self.assertFalse(out['phases']['R10-02']['complete'])
        self.assertFalse(f.o._r10_cart.legal_arrival)
        self.assertFalse(out['terminal'])
        self.assertFalse(results[-1][0])
        self.assertFalse(ev._r10_cart.arrived)
        self.assertFalse(ev._r10_cart.violations,ev._r10_cart.violations)
    def test_second_box_before_first_release_is_allowed(self):
        f=Fixture();f.push();out=f.acquire_both()
        self.assertTrue(out['phases']['R10-03']['complete'])
        self.assertTrue(out['phases']['R10-05']['complete'])
        self.assertFalse(out['phases']['R10-04']['complete'])
        self.assertFalse(out['fatal_events'],out['fatal_events'])
        out=f.place('R23',1.7)
        self.assertFalse(out['terminal'])
        out=f.place('R20',1.3)
        self.assertTrue(out['terminal'],out)
        self.assertTrue(all(p['complete'] for p in out['phases'].values()))
    def test_cargo_outside_before_arrival_can_still_complete(self):
        from humanoidbench.execution.evaluator import Evaluator
        from humanoidbench.execution.geometry import Geometry
        f=Fixture();ev=Evaluator(f.e,Geometry(f.e));ev.register(f.e.task['objects'])
        stage={'kind':'grasp','object':'R23','hand':'right'};context={}
        results=[];f.source_hook=lambda:results.append(ev.check(stage,context))
        f.pose('R23',[4.68,2.2,.5499]);out=f.tick(75)
        self.assertFalse(f.o._r10_cart.evidence['loaded_cart'])
        self.assertFalse(out['fatal_events'],out['fatal_events'])
        self.assertFalse(ev._r10_cart.violations,ev._r10_cart.violations)
        f.push()
        for i,name in enumerate(('R23','R20')):
            stage={'kind':'grasp','object':name,'hand':'right'};context={}
            f.acquire(name,1.36 if name=='R20' else 1.64)
            self.assertTrue(results[-1][0],results[-1])
            stage={'kind':'place','object':name,'destination':'R01','mode':'surface'}
            out=f.place(name,1.7 if i==0 else 1.3)
            self.assertTrue(results[-1][0],results[-1])
        self.assertTrue(out['terminal'],out)
        self.assertFalse(out['fatal_events'],out['fatal_events'])
        self.assertFalse(ev._r10_cart.violations,ev._r10_cart.violations)
    def test_simultaneous_or_peer_supported_acquire_before_push_is_allowed(self):
        from humanoidbench.execution.evaluator import Evaluator
        from humanoidbench.execution.geometry import Geometry
        for stacked in (False,True):
            with self.subTest(stacked=stacked):
                f=Fixture();ev=Evaluator(f.e,Geometry(f.e));ev.register(f.e.task['objects'])
                stage={'kind':'grasp','object':'R20','hand':'right'};context={}
                results=[];f.source_hook=lambda:results.append(ev.check(stage,context))
                out=f.acquire_both(stacked=stacked)
                self.assertTrue(out['phases']['R10-03']['complete'])
                self.assertTrue(out['phases']['R10-05']['complete'])
                self.assertTrue({'R20','R23'}.issubset(ev._r10_cart.acquired))
                self.assertFalse(out['fatal_events'],out['fatal_events'])
                self.assertFalse(ev._r10_cart.violations,ev._r10_cart.violations)
                if stacked:
                    contacts=f.o._contact_snapshot
                    self.assertFalse(contacts['R23']['hands'])
                    self.assertTrue(contacts['R23']['upward_load_bodies']&f.o.groups['R20'])
                for name,y in [('R23',1.7),('R20',1.3)]:
                    stage={'kind':'place','object':name,'destination':'R01','mode':'surface'}
                    out=f.place(name,y)
                    self.assertTrue(results[-1][0],results[-1])
                self.assertFalse(out['terminal'])
                stage={'kind':'push','object':'R10_shopping_cart'}
                context={'goal':np.array([3.18,1.5]),'start_center':ev.g.center('R10_shopping_cart')}
                out=f.push(follow_cargo=False)
                self.assertTrue(results[-1][0],results[-1])
                stage={'kind':'cargo','object':'R23','destination':'R01','mode':'surface'}
                out=f.tick(120)
                self.assertTrue(results[-1][0],results[-1])
                self.assertTrue(out['terminal'],out)
                self.assertTrue(all(p['complete'] for p in out['phases'].values()))
                self.assertFalse(out['fatal_events'],out['fatal_events'])
                self.assertFalse(ev._r10_cart.violations,ev._r10_cart.violations)
    def test_peer_support_still_connected_to_cart_is_not_acquisition(self):
        from humanoidbench.execution.evaluator import Evaluator
        from humanoidbench.execution.geometry import Geometry
        # Taller lower cargo isolates the support-graph condition: the top box
        # is fully above the rim, while the hand-contacted base rests on cart.
        tall='<body name="R20" pos="4.68 1.36 .5499"><freejoint/><geom type="box" pos="0 0 .17" size=".04 .06 .17" mass=".2"/></body>'
        original='<body name="R20" pos="4.68 1.36 .5499"><freejoint/><geom type="box" pos="0 0 .11" size=".04 .06 .11" mass=".2"/></body>'
        f=Fixture(XML.replace(original,tall));ev=Evaluator(f.e,Geometry(f.e));ev.register(f.e.task['objects'])
        stage={'kind':'grasp','object':'R23','hand':'right'};context={}
        results=[];f.source_hook=lambda:results.append(ev.check(stage,context))
        f.pose('R20',[4.68,1.5,.5499]);f.pose('R23',[4.68,1.5,.8898])
        f.pose('g1_right_hand_palm_link',[4.735,1.5,.72]);out=f.tick(75)
        contacts=f.o._contact_snapshot
        self.assertTrue(contacts['R20']['hands'])
        self.assertTrue(contacts['R20']['upward_load_bodies']&f.o.groups['R10_shopping_cart'])
        self.assertTrue(contacts['R23']['upward_load_bodies']&f.o.groups['R20'])
        self.assertGreater(f.o.geometry.bounds('R23')[0][2],.825)
        self.assertFalse(out['phases']['R10-05']['complete'])
        self.assertNotIn('R23',ev._r10_cart.acquired)
        self.assertFalse(results[-1][0])
        self.assertFalse(out['fatal_events'],out['fatal_events'])
    def test_cart_can_leave_dock_after_historical_arrival_and_task_can_finish(self):
        from humanoidbench.execution.evaluator import Evaluator
        from humanoidbench.execution.geometry import Geometry
        f=Fixture();ev=Evaluator(f.e,Geometry(f.e));ev.register(f.e.task['objects'])
        stage={'kind':'push','object':'R10_shopping_cart'}
        context={'goal':np.array([3.18,1.5]),'start_center':ev.g.center('R10_shopping_cart')}
        results=[];f.source_hook=lambda:results.append(ev.check(stage,context))
        f.push();f.pose('R10_shopping_cart',[3.78,1.5,0]);f.cart_x=3.78
        out=f.tick(75)
        self.assertGreater(f.o._r10_cart.evidence['target_distance_m'],.5)
        self.assertTrue(out['phases']['R10-02']['complete'])
        self.assertFalse(out['fatal_events'],out['fatal_events'])
        self.assertFalse(ev._r10_cart.violations,ev._r10_cart.violations)
        for i,name in enumerate(('R23','R20')):
            stage={'kind':'grasp','object':name,'hand':'right'};context={}
            f.acquire(name,1.36 if name=='R20' else 1.64)
            self.assertTrue(results[-1][0],results[-1])
            stage={'kind':'place','object':name,'destination':'R01','mode':'surface'}
            out=f.place(name,1.7 if i==0 else 1.3)
            self.assertTrue(results[-1][0],results[-1])
        stage={'kind':'cargo','object':'R20','destination':'R01','mode':'surface'}
        out=f.tick(120)
        self.assertTrue(results[-1][0],results[-1])
        self.assertTrue(out['terminal'],out)
        self.assertTrue(all(p['complete'] for p in out['phases'].values()))
        self.assertFalse(out['fatal_events'],out['fatal_events'])
    def test_real_box_drop_on_floor_is_still_rejected(self):
        from humanoidbench.execution.evaluator import Evaluator
        from humanoidbench.execution.geometry import Geometry
        f=Fixture();ev=Evaluator(f.e,Geometry(f.e));ev.register(f.e.task['objects'])
        stage={'kind':'push','object':'R10_shopping_cart'}
        context={'goal':np.array([3.18,1.5]),'start_center':ev.g.center('R10_shopping_cart')}
        results=[];f.source_hook=lambda:results.append(ev.check(stage,context))
        f.pose('R23',[4.68,1.64,-.0001]);out=f.tick(30)
        self.assertTrue(any(x['code']=='constraint:r10_box_drop_R23' for x in out['fatal_events']))
        self.assertTrue(ev._r10_cart.violations.get('box_drop_R23'))
        self.assertFalse(results[-1][0])
    def test_source_executor_requires_same_push_and_legal_arrival(self):
        from humanoidbench.execution.evaluator import Evaluator
        from humanoidbench.execution.geometry import Geometry
        f=Fixture();ev=Evaluator(f.e,Geometry(f.e));ev.register(f.e.task['objects'])
        stage={'kind':'push','object':'R10_shopping_cart'}
        context={'goal':np.array([3.18,1.5]),'start_center':ev.g.center('R10_shopping_cart')}
        results=[]
        f.source_hook=lambda:results.append(ev.check(stage,context))
        f.push()
        self.assertTrue(results[-1][0],results[-1])
        self.assertTrue(results[-1][1]['r10_cart_protocol']['legal_arrival_observed'])
        for i,name in enumerate(('R20','R23')):
            stage={'kind':'grasp','object':name,'hand':'right'};context={}
            f.acquire(name,1.36 if name=='R20' else 1.64)
            self.assertTrue(results[-1][0],results[-1])
            stage={'kind':'place','object':name,'destination':'R01','mode':'surface'}
            f.place(name,1.3 if i==0 else 1.7)
            self.assertTrue(results[-1][0],results[-1])
        stage={'kind':'cargo','object':'R23','destination':'R01','mode':'surface'}
        f.tick(120);self.assertTrue(results[-1][0],results[-1])
        f.pose('R20',[3,2,.2]);f.tick(1)
        self.assertFalse(results[-1][0], 'Source final cargo must recheck both boxes together')
    def test_source_executor_allows_backward_corrections_and_complete_unload(self):
        from humanoidbench.execution.evaluator import Evaluator
        from humanoidbench.execution.geometry import Geometry
        for order in [('R20','R23'),('R23','R20')]:
            with self.subTest(order=order):
                f=Fixture();ev=Evaluator(f.e,Geometry(f.e));ev.register(f.e.task['objects'])
                stage={'kind':'push','object':'R10_shopping_cart'}
                context={'goal':np.array([3.18,1.5]),'start_center':ev.g.center('R10_shopping_cart')}
                results=[];f.source_hook=lambda:results.append(ev.check(stage,context))
                out=f.push(BACKWARD_CORRECTION_CHECKPOINTS)
                protocol=ev._r10_cart
                self.assertGreater(protocol.backward_path,.80)
                self.assertFalse(protocol.violations,protocol.violations)
                self.assertTrue(results[-1][0],results[-1])
                self.assertTrue(results[-1][1]['r10_cart_protocol']['legal_arrival_observed'])
                for i,name in enumerate(order):
                    stage={'kind':'grasp','object':name,'hand':'right'};context={}
                    f.acquire(name,1.36 if name=='R20' else 1.64)
                    self.assertTrue(results[-1][0],results[-1])
                    stage={'kind':'place','object':name,'destination':'R01','mode':'surface'}
                    out=f.place(name,1.3 if i==0 else 1.7)
                    self.assertTrue(results[-1][0],results[-1])
                stage={'kind':'cargo','object':order[-1],'destination':'R01','mode':'surface'}
                out=f.tick(120)
                self.assertTrue(results[-1][0],results[-1])
                self.assertFalse(protocol.violations,protocol.violations)
                self.assertTrue(out['terminal'],out)
                self.assertTrue(all(p['complete'] for p in out['phases'].values()))
                self.assertTrue(out['constraints_ok'])
                self.assertFalse(out['fatal_events'],out['fatal_events'])
    def test_source_executor_partial_wheel_unloading_allows_complete_task(self):
        from humanoidbench.execution.evaluator import Evaluator
        from humanoidbench.execution.geometry import Geometry
        for count,order in [(1,('R20','R23')),(2,('R23','R20'))]:
            with self.subTest(unloaded_wheels=count):
                f=Fixture();ev=Evaluator(f.e,Geometry(f.e));ev.register(f.e.task['objects'])
                stage={'kind':'push','object':'R10_shopping_cart'}
                context={'goal':np.array([3.18,1.5]),'start_center':ev.g.center('R10_shopping_cart')}
                results=[];f.source_hook=lambda:results.append(ev.check(stage,context))
                unloaded=f.unload_wheels(count);out=f.tick(75)
                protocol=ev._r10_cart
                for name in unloaded:self.assertEqual(protocol.evidence['wheel_ground_support_forces_n'][name],0.)
                self.assertTrue(protocol.evidence['grounded'],protocol.evidence)
                self.assertFalse(protocol.violations,protocol.violations)
                f.push();self.assertTrue(results[-1][0],results[-1])
                for i,name in enumerate(order):
                    stage={'kind':'grasp','object':name,'hand':'right'};context={}
                    f.acquire(name,1.36 if name=='R20' else 1.64)
                    self.assertTrue(results[-1][0],results[-1])
                    stage={'kind':'place','object':name,'destination':'R01','mode':'surface'}
                    out=f.place(name,1.3 if i==0 else 1.7)
                    self.assertTrue(results[-1][0],results[-1])
                stage={'kind':'cargo','object':order[-1],'destination':'R01','mode':'surface'}
                out=f.tick(120)
                self.assertTrue(results[-1][0],results[-1])
                self.assertFalse(protocol.violations,protocol.violations)
                self.assertTrue(out['terminal'],out)
                self.assertTrue(all(p['complete'] for p in out['phases'].values()))
                self.assertTrue(out['constraints_ok'])
                self.assertFalse(out['fatal_events'],out['fatal_events'])
                for name in unloaded:self.assertEqual(protocol.evidence['wheel_ground_support_forces_n'][name],0.)


if __name__=='__main__':unittest.main(verbosity=2)
