#!/usr/bin/env python3
"""Pure CPU regression tests and bounded synthetic profiling (no simulator)."""
from copy import deepcopy
import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np

from g1_motion_quality import (MotionQualityAccumulator, QUALITY_KEYS,
    build_reference_from_trace, compare_initial_states, initial_state_from_sample,
    jerk_diagnostic, load_config, load_reference_bank, replay_quality_trace,
    sparc, support_margin)
from g1_motion_quality_io import QualityTraceWriter, atomic_json

I = np.eye(3).tolist()

def initial():
    return dict(task_id='H05', scene='reference_apartment', epoch=4,
        binding_sha256='fixture-bindings', model_signature='fixture-fixed-layout',
        robot=dict(position=[0., 0., .8], rotation=I, joint_positions=[0., 0.]),
        objects={'box':dict(position=[0.,0.,.8],rotation=I,soft_body=False)},
        goals={'table':dict(position=[1.,0.,.7],rotation=I)})


def sample(t, x=None, *, pid='H05-02', task='H05', complete=False, active=True, monitor=False,
           hold=False, relation_speed=0., effective_progress=None, kind='above', attempt=0):
    if x is None:
        x = t*.1
    phase = dict(phase_id=pid, object_id='box', destination_id='table', kind=kind,
                 active=active, monitor=monitor, complete=complete, current=False,
                 legal_hold=hold, attempt=attempt, task_point=[x,0.,.8],
                 relation_frames=['left'], maintain_contact=True,
                 balance_mode='task_posture')
    if effective_progress is not None:
        phase['effective_progress'] = effective_progress
    return dict(schema_version=1, task_id=task, epoch=4, sim_time=float(t),
        robot=dict(joint_positions=[0.,0.],joint_velocities=[0.,0.],
                   pelvis_position=[0.,0.,.8],pelvis_up=[0.,0.,1.],
                   com_position=[0.,0.,.8],com_velocity=[0.,0.,0.],
                   support_polygon_xy=[[-.1,-.1],[.1,-.1],[.1,.1],[-.1,.1]],
                   feet={side:dict(support_contact=True,slip_speed_mps=0.) for side in ['left','right']},
                   hands={}),
        objects={'box':dict(available=True,soft_body=False,position=[x,0.,.8],rotation=I,
            linear_velocity=[.1,0.,0.],angular_velocity=[0.,0.,0.],relative_to={
                'left':dict(position=[0.,0.,0.],rotation=I,linear_velocity=[relation_speed,0.,0.],
                            angular_velocity=[0.,0.,0.],contact=True,contact_force_n=20.)})},
        contacts=dict(available=True,dt_s=.01,groups={}),phases=[phase],unavailable=[])


def run_stream(engine, start=0., duration=1., fn=None):
    for t in np.arange(start, start+duration+.000001,.01):
        engine.add_sample(fn(float(t)) if fn else sample(float(t)))
    return engine


def detail(engine, key, pid='H05-02'):
    return engine.snapshot()['phase_quality'][pid]['metric_details'][key]


class QualityTests(unittest.TestCase):
    def engine(self, **kw):
        return MotionQualityAccumulator('H05', initial_state=initial(), **kw)

    def test_sparc_primary_gaussian(self):
        t=np.arange(-1.,1.,.01)
        self.assertAlmostEqual(sparc(np.exp(-5*t*t),100.),-1.41403,places=4)
        self.assertIsNone(sparc(np.zeros(100),100.))
        self.assertIsNone(sparc([1.,float('nan'),2.],100.))

    def test_sparc_multiple_arrests_worse(self):
        t=np.arange(-1.,1.,.01); smooth=np.exp(-5*t*t)
        jagged=smooth*(.4+.6*np.cos(20*t)**2)
        self.assertLess(sparc(jagged,100.), sparc(smooth,100.))

    def test_jerk_is_diagnostic(self):
        t=np.linspace(0.,1.,101); p=np.column_stack([t*t*t,np.zeros((101,2))])
        self.assertAlmostEqual(jerk_diagnostic(p,t),6.,places=6)

    def test_support_margin_true_polygon(self):
        polygon=[[-1,-1],[1,-1],[1,1],[-1,1]]
        self.assertAlmostEqual(support_margin([0.,0.],polygon),1.)
        self.assertAlmostEqual(support_margin([1.2,0.],polygon),-.2)
        self.assertIsNone(support_margin([0.,0.],[[-1,0],[1,0]]))

    def test_unchanged_baseline_office_retail_renumber_extension_and_hash(self):
        baseline=load_config(Path(__file__).parent/'configs/g1_motion_quality_regrasp.json')
        old=baseline['task_phase_profiles']
        self.assertEqual(len(old),40)
        self.assertEqual(sum(map(len,old.values())),131)
        c=load_config(); current=c['task_phase_profiles']
        unchanged={tid:profiles for tid,profiles in old.items() if tid not in ('O08','O09','R06','R08','R09','R10','I10')}
        self.assertEqual({tid:current[tid] for tid in unchanged},unchanged)
        self.assertEqual(current['O09'],{pid.replace('O08-','O09-',1):profile
                                       for pid,profile in old['O08'].items()})
        for previous,tid in (('R06','R09'),('R09','R06')):
            self.assertEqual(current[tid], {pid.replace(previous+'-',tid+'-',1):profile
                                           for pid,profile in old[previous].items()})
        extension={'O08','R08'}
        self.assertEqual(set(current),set(unchanged)|{'O09','R06','R09','R10','I10'}|extension)
        self.assertNotIn('O11',current)
        self.assertNotIn('R11',current)
        self.assertEqual(len(current),40)
        self.assertEqual(sum(map(len,current.values())),129)
        self.assertEqual([p['kind'] for p in current['R10'].values()],
                         ['push_contact','push_enter','acquire','place','acquire','place'])
        self.assertEqual([p['kind'] for p in current['I10'].values()],
                         ['acquire','above','place'])
        self.assertEqual(current['I10']['I10-01'], old['I10']['I10-01'])
        self.assertEqual(current['I10']['I10-02']['kind'], 'above')
        self.assertEqual(current['I10']['I10-02']['balance_mode'], 'dynamic')
        self.assertEqual(current['I10']['I10-03'], old['I10']['I10-02'])
        self.assertTrue(all(len(current[t])==3 for t in extension-{'R08'}))
        self.assertEqual(set(current['R08']), {'R08-01'})
        self.assertEqual(current['R08']['R08-01']['kind'], 'scan_read')
        self.assertEqual(set(c['na_by_task_phase']['R08']['R08-01']),
                         {'smoothness','pathEconomy','timeEfficiency','objectRelation'})
        self.assertEqual(set(c['task_phase_profiles']['O02']), {'O02-01'})
        self.assertEqual(c['task_phase_profiles']['O02']['O02-01']['kind'], 'acquire')
        self.assertEqual(set(c['task_phase_profiles']['O02']['O02-01']['metrics']), set(QUALITY_KEYS))
        self.assertEqual(set(c['weights']['fluency']),set(QUALITY_KEYS[:4]))
        self.assertEqual(c['config_sha256'],load_config()['config_sha256'])

    def test_mode_exact_values(self):
        with self.assertRaises(ValueError): self.engine(mode='evaluation')

    def test_i10_versioned_bindings_and_other_profiles_unchanged(self):
        from g1_motion_quality_observer import load_task_bindings
        from g1_scoring_observer import task_rules
        root = Path(__file__).parent / 'configs'
        before = load_config(root / 'g1_motion_quality_20261124_i10_unload_conveyor.json')
        current = load_config()
        for key in before.keys() - {'version', 'description', 'task_phase_profiles', 'config_sha256', 'weights', 'aggregation_policy'}:
            self.assertEqual(current[key], before[key], key)
        self.assertEqual({k:v for k,v in current['task_phase_profiles'].items() if k not in ('I10','I11','I12','I13')},
                         {k:v for k,v in before['task_phase_profiles'].items() if k not in ('I10','I11','I12','I13')})
        bindings = load_task_bindings()
        previous = load_task_bindings(root / 'g1_motion_quality_tasks_20261124_i10_unload_conveyor.json')
        self.assertEqual(bindings['phase_count'], 138)
        self.assertEqual({k:v for k,v in bindings['tasks'].items() if k != 'I10'},
                         {k:v for k,v in previous['tasks'].items() if k != 'I10'})
        phases = bindings['tasks']['I10']['phases']
        expected = json.loads(json.dumps(task_rules('I10', ['object:0', 'object:1', 'object:2'])))
        self.assertEqual([p['rule'] for p in phases], expected)
        self.assertEqual([p['phase_id'] for p in phases], [f'I10-{i:02d}' for i in range(1, 4)])
        rubric = root / 'g1_task_scoring_rubric_20261125_i10_upper_edge_manual_finish.json'
        self.assertEqual(bindings['rubric_sha256'], hashlib.sha256(rubric.read_bytes()).hexdigest())
        row = next(t for t in json.loads(rubric.read_text())['tasks'] if t['id'] == 'I10')
        # Binding labels are sealed with telemetry and differ from display labels.
        self.assertEqual([p['phase_name'] for p in phases], ['双臂从传送带抱箱离带', '双臂搬至码垛指定空位', '指定空位放稳并松手'])

    def test_live_event_limit_preserves_scores_and_final_evidence(self):
        e=self.engine()
        # Alternating slips create many measured events, like a long live run.
        for i in range(400):
            s=sample(i*.01)
            s['robot']['feet']['left']['slip_speed_mps']=.3 if i%20==1 else 0.
            e.add_sample(s)
        full=e.snapshot()
        live=e.snapshot(event_limit=8)
        for pid, phase in full['phase_quality'].items():
            recent=live['phase_quality'][pid]
            self.assertEqual(phase['components'],recent['components'])
            for key, metric in phase['metric_details'].items():
                limited=recent['metric_details'][key]
                self.assertEqual(metric['value'],limited['value'])
                self.assertEqual(metric['status'],limited['status'])
                self.assertLessEqual(len(limited['penalties']),8)
                if 'penalty_history' in limited['evidence']:
                    self.assertEqual(limited['evidence']['penalty_history']['total_count'],len(metric['penalties']))
        events=full['phase_quality']['H05-02']['metric_details']['balance']['penalties']
        self.assertGreater(len(events),8)
        # A full request in the same sample must not return a limited cache.
        self.assertEqual(e.snapshot(),full)
        limited=e.snapshot(event_limit=8)
        limited['phase_quality']['H05-02']['metric_details']['balance']['penalties'].clear()
        self.assertEqual(len(e.snapshot(event_limit=8)['phase_quality']['H05-02']['metric_details']['balance']['penalties']),8)
        closed=e.close()
        self.assertEqual(closed['phase_quality']['H05-02']['metric_details']['balance']['penalties'],events)
        for bad in (-1,1.5,True):
            with self.assertRaises(ValueError):e.snapshot(event_limit=bad)

    def test_teleop_fixed_and_missing_not_na(self):
        e=self.engine(); e.add_sample(sample(0.))
        self.assertEqual(detail(e,'pathEconomy')['value'],100.)
        self.assertEqual(detail(e,'timeEfficiency')['status'],'fixed')
        self.assertEqual(detail(e,'smoothness')['status'],'not_measured')
        self.assertIsNone(detail(e,'smoothness')['value'])

    def test_autonomous_without_ref_not_100(self):
        e=self.engine(mode='autonomous'); run_stream(e)
        self.assertIsNone(detail(e,'pathEconomy')['value'])
        self.assertEqual(detail(e,'timeEfficiency')['status'],'not_measured')

    def test_pause_cumulative_not_diluted_by_legal_rest(self):
        e=self.engine();run_stream(e,duration=.5)
        run_stream(e,start=.51,duration=1.5,fn=lambda t:sample(t,x=.05))
        first=detail(e,'continuity')['value']; self.assertLess(first,100.)
        run_stream(e,start=2.02,duration=2.,fn=lambda t:sample(t,x=.05,hold=True))
        self.assertAlmostEqual(detail(e,'continuity')['value'],first)
        events=detail(e,'continuity')['penalties'];self.assertEqual(len(events),1)
        self.assertGreater(events[0]['sample_count'],50)

    def test_nontranslational_progress_excludes_pause(self):
        e=self.engine();run_stream(e,duration=.5)
        run_stream(e,start=.51,duration=1.5,fn=lambda t:sample(t,x=.05,effective_progress=True))
        self.assertEqual(detail(e,'continuity')['value'],100.)

    def test_legal_hold_has_continuity_and_explicit_na(self):
        e=MotionQualityAccumulator('H01',initial_state=initial())
        for t in np.arange(0.,1.,.01):
            e.add_sample(sample(float(t),x=.1,task='H01',pid='H01-03',kind='hold'))
        q=e.snapshot()['phase_quality']['H01-03']
        self.assertEqual(q['metric_details']['smoothness']['status'],'not_applicable')
        self.assertEqual(q['metric_details']['continuity']['value'],100.)
        self.assertEqual(q['metric_details']['pathEconomy']['value'],100.)
        self.assertNotIn('pathEconomy',q['quality_source']['applied_na'])

    def test_o08_stationary_hold_declares_smoothness_na_only(self):
        e=MotionQualityAccumulator('O08',initial_state=initial())
        run_stream(e,fn=lambda t:sample(t,x=.1,task='O08',pid='O08-03',kind='hold'))
        q=e.close()['phase_quality']['O08-03']
        self.assertEqual(q['metric_details']['smoothness']['status'],'not_applicable')
        self.assertIsNone(q['metric_details']['smoothness']['value'])
        self.assertEqual(q['quality_source']['applied_na'],['smoothness'])
        self.assertEqual(q['metric_details']['continuity']['value'],100.)
        self.assertEqual(q['metric_details']['pathEconomy']['status'],'fixed')
        self.assertEqual(q['metric_details']['timeEfficiency']['status'],'fixed')
        # Functional success and the other measured quality components still
        # govern the score; an explicitly inapplicable metric has no value.
        from g1_task_scoring import TaskScorer
        scorer=TaskScorer('O08')
        scorer.start(0.)
        scorer.update(dict(sim_time=1.,terminal=True,constraints_ok=True,
            phases={p['id']:dict(complete=True)for p in scorer.task['phases']},
            phase_quality={'O08-03':q}))
        phase=scorer.snapshot()['phases'][2]
        self.assertIsNotNone(phase['F'])
        self.assertEqual(phase['quality_aggregation']['fluency']['excluded_na'],['smoothness'])
        self.assertAlmostEqual(sum(phase['quality_aggregation']['fluency']['effective_weights'].values()),1.)

    def test_o08_missing_movement_quality_remains_unknown(self):
        e=MotionQualityAccumulator('O08',initial_state=initial())
        run_stream(e,fn=lambda t:sample(t,x=.1,task='O08',pid='O08-02',kind='acquire'))
        q=e.close()['phase_quality']['O08-02']
        self.assertEqual(q['metric_details']['smoothness']['status'],'not_measured')
        self.assertIsNone(q['metric_details']['smoothness']['value'])
        self.assertNotIn('smoothness',q['quality_source']['applied_na'])

    def test_pregrasp_relation_na(self):
        e=MotionQualityAccumulator('H01',initial_state=initial())
        run_stream(e,fn=lambda t: sample(t,task='H01',pid='H01-01',kind='contact',relation_speed=1.))
        self.assertEqual(detail(e,'objectRelation','H01-01')['status'],'not_applicable')

    def test_movement_static_smoothness_unknown(self):
        e=self.engine();run_stream(e,fn=lambda t:sample(t,x=0.))
        self.assertIsNone(detail(e,'smoothness')['value'])
        self.assertIsNone(detail(e,'continuity')['value'])

    def test_bending_world_tilt_diagnostic_only(self):
        e=self.engine()
        for t in np.arange(0.,1.,.01):
            s=sample(float(t));s['robot']['pelvis_up']=[.8,0.,.6];e.add_sample(s)
        self.assertEqual(detail(e,'balance')['value'],100.)
        self.assertIn('no calibrated task posture',detail(e,'balance')['evidence']['torso_tilt_not_scored_reason'])

    def test_initial_landing_not_permanent_missing(self):
        e=self.engine()
        for i in range(50):
            s=sample(i*.01)
            if i<3:
                s['robot']['support_polygon_xy']=[]
                for foot in s['robot']['feet'].values():foot['support_contact']=False
            e.add_sample(s)
        self.assertEqual(detail(e,'balance')['value'],100.)
        self.assertEqual(detail(e,'balance')['status'],'measured')

    def test_real_support_loss_penalty_and_degenerate_not_missing(self):
        e=self.engine()
        for i in range(100):
            s=sample(i*.01);s['robot']['support_polygon_xy']=[]
            for foot in s['robot']['feet'].values():foot['support_contact']=False
            e.add_sample(s)
        self.assertLess(detail(e,'balance')['value'],100.)
        e=self.engine()
        for i in range(20):
            s=sample(i*.01);s['robot']['support_polygon_xy']=[[0.,0.]];e.add_sample(s)
        self.assertEqual(detail(e,'balance')['status'],'measured')
        self.assertEqual(detail(e,'balance')['evidence']['support_margin_m'],0.)

    def test_balance_stance_slip_persists(self):
        e=self.engine()
        for t in np.arange(0.,1.,.01):
            s=sample(float(t));s['robot']['feet']['left']['slip_speed_mps']=.3;e.add_sample(s)
        before=detail(e,'balance')['value'];self.assertLess(before,100.)
        run_stream(e,start=1.,duration=1.)
        self.assertAlmostEqual(detail(e,'balance')['value'],before)

    def test_completed_relation_still_monitored(self):
        e=self.engine();run_stream(e,duration=.5)
        e.set_phase_context({'sim_time':.5,'phases':{'H05-02':{'complete':True,'monitor':True}}})
        for t in np.arange(.51,1.51,.01):
            e.add_sample(sample(float(t),complete=True,active=False,monitor=True,relation_speed=.5))
        self.assertLess(detail(e,'objectRelation')['value'],100.)

    def test_cargo_relation_in_carrier_frame(self):
        e=self.engine()
        for t in np.arange(0.,1.,.01):
            s=sample(float(t));cargo=deepcopy(s['objects']['box'])
            cargo['relative_to']={'cart':dict(position=[0.,0.,.2],rotation=I,
                linear_velocity=[.5,0.,0.],angular_velocity=[0.,0.,0.],contact=True)}
            s['objects']['cargo']=cargo
            s['phases'][0]['relations']=[dict(object_id='cargo',frame='cart',maintain_contact=True)]
            e.add_sample(s)
        self.assertLess(detail(e,'objectRelation')['value'],100.)
        self.assertEqual(detail(e,'objectRelation')['penalties'][0]['object_id'],'cargo')
        self.assertEqual(detail(e,'objectRelation')['penalties'][0]['frame'],'cart')

    def test_new_relation_velocity_warmup_not_permanent_missing(self):
        e=self.engine()
        for i in range(100):
            s=sample(i*.01)
            if i==1:s['objects']['box']['relative_to']['left']['velocity_available']=False
            e.add_sample(s)
        self.assertEqual(detail(e,'objectRelation')['value'],100.)
        for i in range(100,150):
            s=sample(i*.01);s['phases'][0]['relation_frames']=[];s['phases'][0]['maintain_contact']=False;e.add_sample(s)
        self.assertEqual(detail(e,'objectRelation')['value'],100.)

    def test_grasp_frame_not_world_speed(self):
        e=self.engine();run_stream(e,fn=lambda t:sample(t,x=t*2.,relation_speed=0.))
        self.assertEqual(detail(e,'objectRelation')['value'],100.)

    def test_retry_penalties_persist(self):
        e=self.engine();run_stream(e,duration=.5,fn=lambda t:sample(t,relation_speed=.5))
        first=detail(e,'objectRelation')['value']
        run_stream(e,start=.51,duration=.5,fn=lambda t:sample(t,relation_speed=.5,attempt=1))
        self.assertLess(detail(e,'objectRelation')['value'],first)

    def test_foot_support_no_hand_impact_penalty(self):
        e=self.engine()
        for t in np.arange(0.,1.,.01):
            s=sample(float(t));s['contacts']['groups']={'foot':dict(category='foot_support',object_id=None,
                normal_impulse_ns=6.,peak_force_n=600.,onset_count=1)};e.add_sample(s)
        self.assertEqual(detail(e,'contact')['value'],100.)

    def test_contact_peak_even_without_new_onset(self):
        e=self.engine()
        for t in np.arange(0.,.5,.01):
            s=sample(float(t));s['contacts']['groups']={'box:left':dict(category='hand_object',object_id='box',
                normal_impulse_ns=1.,peak_force_n=700.,onset_count=0)};e.add_sample(s)
        self.assertLess(detail(e,'contact')['value'],100.)
        self.assertEqual(len(detail(e,'contact')['penalties']),1)

    def test_continuous_contact_peaks_share_one_impact_episode(self):
        e=self.engine();values=[]
        for i in range(20):
            s=sample(i*.01)
            s['contacts']['groups']={'box:left':dict(category='hand_object',object_id='box',
                normal_impulse_ns=1.,peak_force_n=700. if i in (1,11) else 10.,onset_count=1 if i in (1,11) else 0)}
            s['phases'][0]['maintain_contact']=False
            e.add_sample(s)
            if i in (5,15):values.append(detail(e,'contact')['value'])
        self.assertEqual(values[1],values[0])

    def test_no_duplicate_dt_but_terminal_context_retained(self):
        e=self.engine();run_stream(e,duration=.5)
        prior=e.snapshot()['phase_quality']['H05-02']['phase_stats']['duration_s']
        e.set_phase_context({'sim_time':.5,'phases':{'H05-02':{'complete':True}}})
        e.add_sample(sample(.5,complete=True))
        result=e.close()['phase_quality']['H05-02']['phase_stats']
        self.assertTrue(result['complete']);self.assertAlmostEqual(result['duration_s'],prior)
        self.assertEqual(result['end_sim_time'],.5)

    def test_close_preserves_provisional_smoothness(self):
        e=self.engine();run_stream(e,fn=lambda t:sample(t,x=(t-.5)**3+.125))
        a=detail(e,'smoothness')['value'];b=e.close()['phase_quality']['H05-02']['metric_details']['smoothness']['value']
        self.assertAlmostEqual(a,b)

    def test_bimanual_worst_channel(self):
        a=self.engine();b=self.engine()
        for t in np.arange(0.,2.,.01):
            x=.1*(math.erf((t-1.)*3.)+1.)
            left=[x,0.,.8]; right=[x+.007*math.sin(45*t),0.,.8]
            s=sample(float(t),x=x); s['phases'][0]['task_points']={'left':left,'right':right};a.add_sample(s)
            s=deepcopy(s);s['phases'][0]['task_points']={'left':right};b.add_sample(s)
        qa=a.close()['phase_quality']['H05-02']['metric_details']['smoothness']['value']
        qb=b.close()['phase_quality']['H05-02']['metric_details']['smoothness']['value']
        self.assertAlmostEqual(qa,qb)

    def test_initial_match_and_obstacle_reject(self):
        self.assertTrue(compare_initial_states(initial(),initial())['matched'])
        altered=initial();altered['model_signature']='other-fixed-obstacle-layout'
        self.assertFalse(compare_initial_states(initial(),altered)['matched'])
        altered=initial();altered['objects']['box']['position'][0]+=.1
        self.assertFalse(compare_initial_states(initial(),altered)['matched'])
        self.assertFalse(compare_initial_states({}, {})['matched'])

    def test_movable_goal_and_fixed_goal_different_rules(self):
        a=initial();b=initial()
        a['goals']['table'].update(movable=True,frame='object:table')
        b['goals']['table'].update(movable=True,frame='object:table')
        b['goals']['table']['position'][0]+=.02
        self.assertTrue(compare_initial_states(a,b)['matched'])
        a['goals']['table'].update(movable=False,frame='world')
        b['goals']['table'].update(movable=False,frame='world')
        self.assertFalse(compare_initial_states(a,b)['matched'])

    def test_absolute_goal_spec_mismatch(self):
        a=initial();b=initial();a['goal_signature']='dock-a';b['goal_signature']='dock-b'
        self.assertFalse(compare_initial_states(a,b)['matched'])

    def make_trace(self, root, *, successful=True):
        trace=root/'trace.jsonl';config=load_config()
        writer=QualityTraceWriter(trace,dict(task_id='H05',mode='teleop',config=config,initial_state=initial()))
        for t in np.arange(0.,1.001,.01):writer.emit('sample',sample(float(t)))
        writer.emit('context',{'sim_time':1.,'phases':{'H05-02':{'complete':True}}})
        final=dict(success=successful,execution_valid=True,terminal=successful,constraints_ok=True)
        self.assertTrue(writer.close(final)['complete'])
        return trace

    def make_idle_prefix_trace(self, root, *, early_motion=False, rotation=False, current=False, missing_rotation=False):
        trace=root/'idle-trace.jsonl';writer=QualityTraceWriter(trace,dict(task_id='H05',mode='teleop',config=load_config(),initial_state=initial()))
        for i in range(151):
            t=i*.01; origin=.25 if early_motion else .5
            x=.1*max(0.,t-origin)
            value=sample(t,x=x,pid='H05-01',kind='acquire',effective_progress=(t>origin))
            r=np.eye(3)
            if rotation and t>=.2:
                theta=.001;r=np.array([[math.cos(theta),-math.sin(theta),0.],[math.sin(theta),math.cos(theta),0.],[0.,0.,1.]])
            point=dict(position=[x,0.,.8],rotation=r.tolist())
            if missing_rotation and i==10:point.pop('rotation')
            value['phases'][0]['task_points']={'left':point}
            value['phases'][0]['current']=bool(current and .2<=t<=.3)
            value['robot'].update(pelvis_position=[.002,0.,.8],pelvis_rotation=I)
            value['objects']['box']['position']=[.003+x,0.,.8]
            writer.emit('sample',value)
        writer.emit('context',dict(sim_time=1.5,phases={'H05-01':dict(complete=True)}))
        self.assertTrue(writer.close(dict(success=True,execution_valid=True,terminal=True,constraints_ok=True))['complete'])
        return trace

    def test_idle_prefix_trim_replays_actual_saved_interval(self):
        with tempfile.TemporaryDirectory() as td:
            trace=self.make_idle_prefix_trace(Path(td))
            ref=build_reference_from_trace(trace,collected=True,episode_index=0,clip_start=.5,clip_end=1.5,epoch=4)
            self.assertTrue(ref['eligible']);self.assertTrue(ref['prefix_trim']['applied'])
            phase=ref['phases']['H05-01']
            self.assertAlmostEqual(phase['start_sim_time'],.5)
            self.assertAlmostEqual(phase['duration_s'],1.)
            self.assertAlmostEqual(phase['path_m'],.1)
            self.assertEqual(ref['initial_state']['robot']['position'],[.002,0.,.8])
            self.assertEqual(ref['initial_state']['objects']['box']['position'],[.003,0.,.8])
            self.assertEqual(ref['initial_state']['model_signature'],initial()['model_signature'])
            # Reference-only trim never changes the online/replayed phase clock.
            full=replay_quality_trace(trace)
            self.assertAlmostEqual(full['phase_quality']['H05-01']['phase_stats']['duration_s'],1.5)
            self.assertEqual(full['phase_quality']['H05-01']['phase_stats']['start_sim_time'],0.)

    def test_action_before_recording_cannot_be_trimmed(self):
        with tempfile.TemporaryDirectory() as td:
            trace=self.make_idle_prefix_trace(Path(td),early_motion=True)
            ref=build_reference_from_trace(trace,collected=True,episode_index=0,clip_start=.5,clip_end=1.5)
            self.assertFalse(ref['prefix_trim']['applied']);self.assertNotIn('H05-01',ref['phases'])
            self.assertIn('translation',ref['prefix_trim']['reason'])
            self.assertIn('effective task progress',ref['prefix_trim']['reason'])

    def test_idle_prefix_rotation_is_not_idle(self):
        with tempfile.TemporaryDirectory() as td:
            trace=self.make_idle_prefix_trace(Path(td),rotation=True)
            ref=build_reference_from_trace(trace,collected=True,episode_index=0,clip_start=.5,clip_end=1.5)
            self.assertFalse(ref['prefix_trim']['applied'])
            self.assertIn('rotation occurred',ref['prefix_trim']['reason'])

    def test_idle_prefix_predicate_progress_is_not_idle(self):
        with tempfile.TemporaryDirectory() as td:
            trace=self.make_idle_prefix_trace(Path(td),current=True)
            ref=build_reference_from_trace(trace,collected=True,episode_index=0,clip_start=.5,clip_end=1.5)
            self.assertFalse(ref['prefix_trim']['applied'])
            self.assertIn('predicate/current/completion',ref['prefix_trim']['reason'])

    def test_idle_prefix_missing_orientation_not_assumed_static(self):
        with tempfile.TemporaryDirectory() as td:
            trace=self.make_idle_prefix_trace(Path(td),missing_rotation=True)
            ref=build_reference_from_trace(trace,collected=True,episode_index=0,clip_start=.5,clip_end=1.5)
            self.assertFalse(ref['prefix_trim']['applied'])
            self.assertIn('rotation evidence unavailable',ref['prefix_trim']['reason'])

    def test_idle_prefix_missing_exact_boundary_sample_refused(self):
        with tempfile.TemporaryDirectory() as td:
            trace=self.make_idle_prefix_trace(Path(td))
            ref=build_reference_from_trace(trace,collected=True,episode_index=0,clip_start=.505,clip_end=1.5)
            self.assertFalse(ref['prefix_trim']['applied'])
            self.assertIn('exact clip-start sample',ref['prefix_trim']['reason'])

    def test_reference_saved_full_success_only(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);trace=self.make_trace(root)
            candidate=build_reference_from_trace(trace);self.assertFalse(candidate['eligible'])
            ref=build_reference_from_trace(trace,collected=True,episode_index=0,clip_start=0.,clip_end=1.,epoch=4)
            self.assertTrue(ref['eligible']);self.assertEqual(set(ref['phases']),{'H05-02'})
            partial=build_reference_from_trace(trace,collected=True,episode_index=0,clip_start=.1,clip_end=1.,epoch=4)
            self.assertFalse(partial['eligible'])
            discarded=build_reference_from_trace(trace,collected=True,episode_index=0,clip_start=0.,clip_end=1.,discarded=True)
            self.assertFalse(discarded['eligible'])

    def test_reference_tolerance_explicit(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);trace=self.make_trace(root)
            ref=build_reference_from_trace(trace,collected=True,episode_index=0,clip_start=0.,clip_end=.99,coverage_tolerance_s=.02)
            self.assertTrue(ref['eligible']);self.assertAlmostEqual(ref['phases']['H05-02']['boundary_coverage']['end_after_clip_s'],.01)
            self.assertEqual(ref['clip_end'],.99)

    def test_failed_demo_no_reference(self):
        with tempfile.TemporaryDirectory() as td:
            trace=self.make_trace(Path(td),successful=False)
            ref=build_reference_from_trace(trace,collected=True,episode_index=0,clip_start=0.,clip_end=1.)
            self.assertFalse(ref['eligible'])

    def test_reference_hash_portable_discovery_and_eval(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); episode=root/'meta/motion_quality/episodes/0';episode.mkdir(parents=True)
            trace=self.make_trace(episode)
            ref=build_reference_from_trace(trace,episode/'reference.json',collected=True,episode_index=0,clip_start=0.,clip_end=1.,epoch=4)
            self.assertEqual(ref['trace']['path'],'trace.jsonl')
            bank=load_reference_bank(root,task_id='H05');self.assertEqual(len(bank),1)
            e=self.engine(mode='autonomous',reference=bank)
            run_stream(e,fn=lambda t:sample(t,x=.3*t))
            e.set_phase_context({'sim_time':1.,'phases':{'H05-02':{'complete':True}}})
            self.assertEqual(detail(e,'pathEconomy')['value'],0.)
            trace.write_text(trace.read_text()+'\n')
            with self.assertRaises(ValueError):load_reference_bank(root)

    def test_config_mismatch_ref_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            trace=self.make_trace(Path(td));ref=build_reference_from_trace(trace,collected=True,episode_index=0,clip_start=0.,clip_end=1.)
            c=load_config();c['continuity']['pause_grace_s']=.4
            e=self.engine(mode='autonomous',config=c,reference=ref);run_stream(e)
            self.assertIsNone(detail(e,'pathEconomy')['value'])

    def test_trace_replay_and_json_finite(self):
        with tempfile.TemporaryDirectory() as td:
            trace=self.make_trace(Path(td));result=replay_quality_trace(trace)
            self.assertTrue(result['phase_quality']['H05-02']['phase_stats']['complete'])
            json.dumps(result,allow_nan=False)


def profile(duration):
    e=MotionQualityAccumulator('H05',initial_state=initial())
    add_ms=[];snap_ms=[]
    for i in range(int(duration*100)+1):
        t=i*.01;s=sample(t,x=.1*t+.003*math.sin(4*t))
        begin=time.perf_counter();e.add_sample(s);add_ms.append((time.perf_counter()-begin)*1000.)
        if i%5==0:
            e.set_phase_context({'sim_time':t,'phases':{'H05-02':{'complete':False}}})
            begin=time.perf_counter();e.snapshot();snap_ms.append((time.perf_counter()-begin)*1000.)
    def stats(values):
        return dict(mean_ms=float(np.mean(values)),p95_ms=float(np.percentile(values,95)),max_ms=max(values),count=len(values))
    return dict(duration_sim_s=duration,sample_add=stats(add_ms),snapshot_20hz=stats(snap_ms),
                output_bytes=len(json.dumps(e.snapshot())),notes='Pure single active-phase CPU synthetic; no MuJoCo/SONIC/render/physical closed-loop validation.')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output-dir',default='motion-quality-validation/pure-cpu');args=parser.parse_args()
    output=Path(args.output_dir);output.mkdir(parents=True,exist_ok=True)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(QualityTests))
    report=dict(status='PASS' if result.wasSuccessful() else 'FAIL',tests_run=result.testsRun,
                failures=[str(x) for x in result.failures],errors=[str(x) for x in result.errors],
                config_sha256=load_config()['config_sha256'],source_sha256=hashlib.sha256(Path(__file__).with_name('g1_motion_quality.py').read_bytes()).hexdigest(),
                profiles=[profile(10.),profile(60.)])
    atomic_json(output/'report.json',report);print(json.dumps(report,ensure_ascii=False,indent=2));return 0 if result.wasSuccessful() else 1


if __name__=='__main__':raise SystemExit(main())
