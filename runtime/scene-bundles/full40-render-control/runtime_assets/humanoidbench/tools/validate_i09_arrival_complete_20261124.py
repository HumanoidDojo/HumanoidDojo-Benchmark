"""Re-evaluate recorded I09 arrival using production placement/observer/runtime.

Raw geometry, contacts and velocities are replayed. No phase completions or
holds are injected. This is a predicate/state-machine test, not a simulation
or DDS/controller trajectory replay. Historical data remains unchanged.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import uuid
from unittest.mock import patch

import numpy as np

ROOT = Path('/home/wbc/projects/humanoidbench')
TOOLS = Path('/home/wbc/BenchMark/robocasa-tools')
OUT = ROOT/'artifacts/i09_arrival_complete_20261124'
RUN = TOOLS/'g1-humanoidbench-teleop/factory_I09_20261124_161504_631915'
EPISODE = '32d69c90fb5b4d3ba018da1c2d096fe6'
TRACE = RUN/f'scoring/motion_quality/{EPISODE}/trace.jsonl'
HISTORY = RUN/f'scoring/episodes/{EPISODE}.json'
sys.path[:0] = [str(TOOLS), str(ROOT), str(ROOT/'tools')]
sys.dont_write_bytecode = True

from humanoidbench.env import SceneEnv
from g1_humanoidbench_tasks import configure
from g1_scoring_observer import SceneScoringObserver, task_rules
from g1_scoring_runtime import ScoringRuntime
from validate_i09_load_relax_20261124 import RecordedMeasurements, EmptyQuality


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frames():
    cache = OUT/'recorded_approach_measurements.json'
    if cache.exists():
        return json.loads(cache.read_text())
    selected, last_sample = [], None
    for line in TRACE.open():
        row=json.loads(line)
        if row['type']=='sample':
            last_sample=row['value']
        elif row['type']=='context' and 280.8<=row['value']['sim_time']<=282.1:
            selected.append((row['value'],copy.deepcopy(last_sample)))
    assert len(selected)>10
    cache.write_text(json.dumps(selected))
    return selected


def make_runtime(env, name):
    env.data.time=0.
    with patch('g1_scoring_observer.SceneScoringObserver', RecordedMeasurements), \
         patch('g1_motion_quality_observer.MotionQualityObserver', EmptyQuality):
        return ScoringRuntime(env, OUT/name, episode_id='VALIDATION-I09-'+name+'-'+uuid.uuid4().hex[:8],
                              defer_sealing=True)


def change(observer,name):
    if name=='outside_201mm':
        state=observer.replay_states['F05']
        goal=np.asarray(observer.task['goals']['push']['F05']['position_xy'])
        state['center'][:2]=goal+np.asarray([.201,0.])
    elif name=='part_outside_basket':
        for key in ('lo','hi'):
            observer.replay_states['F14'][key][0]+=1.
    elif name=='held_part':
        observer.replay_states['F14']['contact']['sides']={'left'}
    elif name=='held_basket':
        observer.replay_states['F12']['contact']['sides']={'right'}
    elif name=='wrong_lower_tier':
        for key in ('lo','hi'):
            observer.replay_states['F12'][key][2]-=.38
    elif name=='no_cart_support':
        observer.replay_states['F12']['contact']['support_contacts']=[]
    elif name=='unsafe_constraints':
        observer.constraints_ok=False
    elif name=='high_relative_velocity':
        for i,obj in enumerate(observer.objects):
            observer.replay_velocities[observer.m.body(obj).id]=np.asarray([0.,0.,3.*i,2.*i,0.,0.])
            observer.replay_states[obj]['v']=2.*i
            observer.replay_states[obj]['w']=3.*i


def run_case(env, name, frame, expect_success):
    runtime=make_runtime(env,name)
    observer=runtime.observer
    observer.load(*frame)
    change(observer,name)
    try:
        with patch('mujoco.mj_objectVelocity',observer.velocity):
            runtime.start()
        snap=runtime.snapshot()
        obs=runtime.last_observation
        assert runtime.finished is expect_success or name=='unsafe_constraints',name
        if expect_success:
            assert snap['finish_reason']=='completed' and snap['success'] and snap['ready_to_finish'],name
            assert obs['terminal'] and all(p['complete'] for p in obs['phases'].values()),name
            assert all(p['evidence']['required_hold_seconds']==0. for p in obs['phases'].values()),name
            assert all(p['evidence']['hold_seconds']==0. for p in obs['phases'].values()),name
            assert all(e['required_hold_seconds']==0. for e in obs['terminal_evidence'].values()),name
            runtime.mark_execution_frozen()
            frozen_time=env.data.time
            for _ in range(10):
                if not runtime.finished:
                    env.step()
                runtime.tick(force=True)
            assert env.data.time==frozen_time and runtime.snapshot()['execution_frozen'],name
        else:
            assert not snap['success'] and not snap['ready_to_finish'],name
            if name!='unsafe_constraints':
                assert not snap['terminal'],name
            assert not snap['execution_frozen'],name
            if name=='unsafe_constraints':
                assert runtime.finished and snap['finish_reason']=='terminated',name
        if name=='high_relative_velocity':
            for p in ('I09-01','I09-02','I09-03','I09-04'):
                ev=obs['phases'][p]['evidence']
                assert ev['relative_speed_mps']>.08 and ev['relative_angular_speed_rps']>.25
                assert ev['relative_stability_required'] is False
        result=dict(passed=True,sim_time=env.data.time,finished=runtime.finished,
            snapshot=runtime.snapshot(),observation=obs,
            validation_scope='recorded raw measurement predicates; no physical trajectory replay')
        (OUT/(name+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2))
        return dict(passed=True,sim_time=env.data.time,finished=runtime.finished,
            finish_reason=snap.get('finish_reason'),terminal=snap['terminal'],
            ready_to_finish=snap['ready_to_finish'],
            execution_frozen=runtime.snapshot()['execution_frozen'])
    finally:
        if runtime.quality_writer:
            status=runtime.quality_writer.close({'validation_fixture':True,'case':name})
            assert status['complete'],status


def continuous(env,selected):
    runtime=make_runtime(env,'continuous_recorded_approach')
    observer=runtime.observer
    try:
        checkpoints=[]
        with patch('mujoco.mj_objectVelocity',observer.velocity):
            for i,frame in enumerate(selected):
                observer.load(*frame)
                if i==0:
                    runtime.start()
                else:
                    runtime.tick(force=True)
                checkpoints.append(dict(sim_time=env.data.time,finished=runtime.finished,
                    distance_m=frame[0]['phases']['I09-06']['evidence']['target_distance_m'],
                    terminal=runtime.last_observation['terminal']))
                if runtime.finished:
                    break
        first_arrival=next(c['sim_time'] for c,s in selected
            if c['phases']['I09-06']['evidence']['target_distance_m']<=.2)
        snap=runtime.snapshot()
        assert runtime.finished and snap['finish_reason']=='completed' and snap['success']
        assert env.data.time==first_arrival
        runtime.mark_execution_frozen()
        return dict(passed=True,first_arrival_s=first_arrival,
            completed_at_s=env.data.time,execution_frozen=runtime.snapshot()['execution_frozen'],
            checkpoints=checkpoints)
    finally:
        if runtime.quality_writer:
            status=runtime.quality_writer.close({'validation_fixture':True,'case':'continuous_recorded_approach'})
            assert status['complete'],status


def unrelated(observer,frame):
    observer.load(*frame)
    prior_path=OUT/'before/g1_scoring_observer.py'
    spec=importlib.util.spec_from_file_location('i09_before_no_dwell',prior_path)
    baseline=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    result={}
    with patch('mujoco.mj_objectVelocity',observer.velocity):
        for task_id in ('I08','I10','H09','O05','R07'):
            observer.task_id=task_id
            assert baseline.task_rules(task_id,observer.objects)==task_rules(task_id,observer.objects)
            compared=0
            for name,dest,mode in (('F14','F12','inside'),('F12','F05','upper')):
                previous=baseline.SceneScoringObserver._placement(observer,name,dest,mode)
                current=SceneScoringObserver._placement(observer,name,dest,mode)
                assert previous==current,(task_id,name,previous,current)
                compared+=1
            result[task_id]=dict(passed=True,rules_identical=True,placement_cases_identical=compared)
    observer.task_id='I09'
    return result


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    selected=frames()
    digest_before=sha(HISTORY)
    first_arrival=next(f for f in selected if f[0]['phases']['I09-06']['evidence']['target_distance_m']<=.2)
    report=dict(all_passed=False,scope='Production _placement + observe + TaskScorer + ScoringRuntime with recorded raw measurements; no physics/DDS replay',
        source_episode=EPISODE,source_trace=str(TRACE),first_arrival_s=first_arrival[0]['sim_time'],
        production_sources={name:sha(TOOLS/name) for name in ('g1_scoring_observer.py','g1_scoring_runtime.py','g1_task_scoring.py','g1_humanoidbench_factory_cart.py')},
        checks={})
    with SceneEnv('factory',robot=True,task='I09') as env:
        configure(env)
        report['checks']['first_arrival_without_history_or_hold_injection']=run_case(env,'first_arrival',first_arrival,True)
        report['checks']['high_relative_velocity_allowed']=run_case(env,'high_relative_velocity',first_arrival,True)
        for name in ('outside_201mm','part_outside_basket','held_part','held_basket','wrong_lower_tier','no_cart_support','unsafe_constraints'):
            report['checks'][name]=run_case(env,name,first_arrival,False)
        report['continuous_recorded_approach']=continuous(env,selected)
        test=make_runtime(env,'unrelated_predicates')
        report['unrelated_tasks']=unrelated(test.observer,first_arrival)
    report['historical_episode_unchanged']=digest_before==sha(HISTORY)
    assert report['historical_episode_unchanged']
    report['historical_episode_sha256']=digest_before
    report['all_passed']=True
    (OUT/'validation_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(dict(all_passed=True,completed_at=report['continuous_recorded_approach']['completed_at_s'],
        checks=list(report['checks']),report=str(OUT/'validation_report.json')),ensure_ascii=False))


if __name__=='__main__':
    main()
