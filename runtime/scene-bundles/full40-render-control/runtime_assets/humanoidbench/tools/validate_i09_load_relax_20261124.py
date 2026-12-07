"""Read-only recorded-measurement replay of I09's relaxed load predicates.

Production _placement, _evaluate, observe, TaskScorer and ScoringRuntime execute.
Only raw geometry/contact/velocity inputs are replayed; this is not MuJoCo or
SONIC trajectory replay, and no historical capture is changed.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path('/home/wbc/projects/humanoidbench')
TOOLS = Path('/home/wbc/BenchMark/robocasa-tools')
OUT = ROOT/'artifacts/i09_load_relax_20261124'
RUN = TOOLS/'g1-humanoidbench-teleop/factory_I09_20261124_155817_0e34e8'
EPISODE = '5d56a80cae754a74ba3ce5187608173c'
TRACE = RUN/f'scoring/motion_quality/{EPISODE}/trace.jsonl'
sys.path[:0] = [str(TOOLS), str(ROOT)]
sys.dont_write_bytecode = True

import mujoco
from humanoidbench.env import SceneEnv
from g1_humanoidbench_tasks import configure
from g1_scoring_observer import SceneScoringObserver, task_rules
from g1_scoring_runtime import ScoringRuntime


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frames():
    cache = OUT/'recorded_approach_measurements.json'
    if cache.exists():
        return json.loads(cache.read_text())
    selected = []
    last_sample = None
    # Parse linearly to preserve correspondence between contacts/velocities and
    # their observation. Only the final approach interval is retained in RAM.
    with TRACE.open() as stream:
        for line in stream:
            record = json.loads(line)
            value = record.get('value', {})
            if record['type'] == 'sample':
                last_sample = value
            elif record['type'] == 'context' and 165 <= value['sim_time'] <= 169.1:
                selected.append((value, copy.deepcopy(last_sample)))
    assert len(selected) > 30
    cache.write_text(json.dumps(selected))
    return selected


class RecordedMeasurements(SceneScoringObserver):
    def start(self):
        super().start()
        self.saved = None
        self.replay_states = {}
        self.replay_regions = {}
        self.replay_velocities = {}
        self._frozen_regions = {}
        self._contact_scope = dict(policy='recorded_solved_measurements')
        return self

    def capture_step(self):
        # Capture sensors are supplied explicitly below, without stepping or
        # pretending that the static fixture represents a trajectory solve.
        self._last_capture = float(self.d.time)
        self._capture_calls += 1

    def _ensure_support_contacts(self):
        pass

    def _state(self, name):
        return self.replay_states[name]

    def _region(self, destination, mode):
        return self.replay_regions[destination, mode]

    def load(self, context, sample):
        self.saved = context
        self.d.time = context['sim_time']
        self.replay_states = {}
        self.replay_regions = {}
        self.replay_velocities = {}
        self.constraints_ok = context['constraints_ok']
        for index, name in enumerate(self.objects):
            evidence = context['phases'][f'I09-{min(index + 1, 5):02d}']['evidence']
            physical = sample['objects'][name]
            world = physical['relative_to']['articulation_parent']
            self.replay_velocities[self.m.body(name).id] = np.r_[
                world['angular_velocity'], world['linear_velocity']]
            if name == 'F05':
                # Physical full-cart AABB center differs negligibly from the
                # saved upper-tier center in XY; arrival margin here is >5cm.
                bounds = np.asarray(evidence['cargo']['target_region'])
                center = bounds.mean(0)
                # Preserve the recorded exact distance/heading around goal.
                goal = np.asarray(evidence['goal_xy'])
                direction = center[:2] - goal
                direction /= np.linalg.norm(direction)
                center[:2] = goal + direction*evidence['target_distance_m']
                bounds = np.stack((center, center))
                self.initial[name]['center'] = center.copy()
                self.initial[name]['center'][0] -= evidence['displacement_m']
                support_contacts = []
                self._seen[name]['handle_seen'] = evidence['handle_control_observed']
                self._seen[name]['hand_contact_seen'] = evidence['hand_control_observed']
            else:
                bounds = np.asarray(evidence['object_bounds'])
                center = bounds.mean(0)
                rule = self.rules[index]
                self.replay_regions[rule['destination'], rule['mode']] = tuple(
                    np.asarray(evidence['target_region']))
                # The recorded solved direct-support load is replayed as a
                # force at the measured object bottom. Zero remains zero.
                support_contacts = []
                if evidence['destination_support']:
                    support_contacts = [dict(
                        body_id=self.m.body(rule['destination']).id,
                        normal_on_object_z=1., position=[*center[:2], bounds[0, 2]],
                        force_on_object_world_n=[0., 0., evidence['destination_support_force_n']])]
            contact = dict(
                sides=set(evidence['contact_sides']), hands=set(evidence['hand_sides']),
                handles=set(evidence['handle_sides']), waist=set(evidence['waist_sides']),
                side_upward_load_n=evidence['side_upward_load_n'],
                upward_load_bodies=set(), support_bodies=set(),
                support_contacts=support_contacts)
            self.replay_states[name] = dict(
                lo=bounds[0].copy(), hi=bounds[1].copy(), center=center.copy(),
                v=evidence['linear_speed_mps'], w=evidence['angular_speed_rps'],
                lift=evidence['lift_m'], velocity_available=evidence['velocity_available'],
                contact=contact, up=1.)

    def velocity(self, model, data, objtype, objid, result, local):
        result[:] = self.replay_velocities.get(objid, np.zeros(6))


class EmptyQuality:
    def __init__(self, env, observer, epoch=None):
        self.env, self.epoch = env, epoch
        self.initial_state = dict(fixture=True, task_id='I09')
    def start(self, epoch=None):
        self.epoch = epoch
    def capture_step(self):
        pass
    def set_phase_context(self, observation):
        pass
    def sample(self, *, copy_output=True):
        return dict(sim_time=float(self.env.data.time), task_id='I09', epoch=self.epoch,
                    initial_state=self.initial_state, phases=[],
                    unavailable=['recorded_measurement_validation_has_no_live_quality_sensors'])


def checks(observer, selected):
    # Use real last approach measurement: thin tube is supported by another
    # tube, and the basket overhangs the upper region by ~6.4 cm.
    context, sample = min(selected, key=lambda f: abs(f[0]['sim_time']-168.96))
    observer.load(context, sample)
    result = {}
    with patch('mujoco.mj_objectVelocity', observer.velocity):
        thin, thin_ev = observer._placement('F14', 'F12', 'inside')
        basket, basket_ev = observer._placement('F12', 'F05', 'upper')
        assert thin and thin_ev['destination_support'] is False
        assert thin_ev['destination_support_required'] is False
        assert basket and basket_ev['authored_xy_inside'] is False
        assert basket_ev['destination_support'] is True
        result['recorded_thin_tube'] = dict(passed=True, evidence=thin_ev)
        result['recorded_overhanging_basket'] = dict(passed=True, evidence=basket_ev)

        state = observer.replay_states['F14']
        saved = copy.deepcopy(state)
        state['lo'][0] += 1.; state['hi'][0] += 1.
        result['outside_basket_rejected'] = not observer._placement('F14', 'F12', 'inside')[0]
        observer.replay_states['F14'] = copy.deepcopy(saved)
        observer.replay_states['F14']['contact']['sides'] = {'left'}
        result['held_part_rejected'] = not observer._placement('F14', 'F12', 'inside')[0]
        observer.replay_states['F14'] = saved
        state = observer.replay_states['F12']
        saved = copy.deepcopy(state)
        state['contact']['sides'] = {'left'}
        result['held_basket_rejected'] = not observer._placement('F12', 'F05', 'upper')[0]
        observer.replay_states['F12'] = copy.deepcopy(saved)
        observer.replay_states['F12']['lo'][2] -= .38
        observer.replay_states['F12']['hi'][2] -= .38
        result['lower_tier_rejected'] = not observer._placement('F12', 'F05', 'upper')[0]
        observer.replay_states['F12'] = copy.deepcopy(saved)
        observer.replay_states['F12']['contact']['support_contacts'] = []
        result['no_cart_support_rejected'] = not observer._placement('F12', 'F05', 'upper')[0]
        observer.replay_states['F12'] = saved

        baseline_path = OUT/'before/g1_scoring_observer.py'
        module_spec = importlib.util.spec_from_file_location('i09_previous_observer', baseline_path)
        baseline = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(baseline)
        original_id = observer.task_id
        unchanged = {}
        for task_id in ('I08', 'I10', 'H09', 'O05'):
            observer.task_id = task_id
            # Compare representative generic placement branches and the full
            # task-rule mapping exactly; specialized desk/table branches were
            # not changed by this I09-scoped patch.
            assert baseline.task_rules(task_id, observer.objects) == task_rules(task_id, observer.objects)
            compared = 0
            for name, destination, mode in (('F14', 'F12', 'inside'), ('F12', 'F05', 'upper')):
                for support in (True, False):
                    old_contacts = observer.replay_states[name]['contact']['support_contacts']
                    if not support:
                        observer.replay_states[name]['contact']['support_contacts'] = []
                    previous = baseline.SceneScoringObserver._placement(observer, name, destination, mode)
                    current = SceneScoringObserver._placement(observer, name, destination, mode)
                    assert previous == current, (task_id, name, previous, current)
                    observer.replay_states[name]['contact']['support_contacts'] = old_contacts
                    compared += 1
            unchanged[task_id] = dict(task_rules_identical=True, generic_placement_cases_identical=compared)
        observer.task_id = original_id
        result['unrelated_tasks'] = unchanged
    for key, value in result.items():
        if isinstance(value, bool):
            assert value, key
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    episode_file = RUN/f'scoring/episodes/{EPISODE}.json'
    previous_digest = sha(episode_file)
    selected = frames()
    report = dict(
        scope='Production placement + observe + scorer/runtime with recorded raw measurements; no physics/DDS replay',
        source_episode=EPISODE, source_trace=str(TRACE),
        production_observer_sha256=sha(TOOLS/'g1_scoring_observer.py'),
        replay_interval_s=[selected[0][0]['sim_time'], selected[-1][0]['sim_time']],
        replay_context_count=len(selected))
    with SceneEnv('factory', robot=True, task='I09') as env:
        configure(env)
        with patch('g1_scoring_observer.SceneScoringObserver', RecordedMeasurements), \
             patch('g1_motion_quality_observer.MotionQualityObserver', EmptyQuality):
            runtime = ScoringRuntime(env, OUT/'recorded_measurement_runtime',
                                     episode_id='VALIDATION-I09-load-relax', defer_sealing=True)
        observer = runtime.observer
        report['checks'] = checks(observer, selected)
        observer.load(*selected[0])
        checkpoints = []
        with patch('mujoco.mj_objectVelocity', observer.velocity):
            runtime.start()
            for context, sample in selected[1:]:
                observer.load(context, sample)
                runtime.tick(force=True)
                snap = runtime.snapshot()
                checkpoints.append(dict(
                    sim_time=context['sim_time'], terminal=snap['terminal'],
                    ready_to_finish=snap['ready_to_finish'], finished=runtime.finished,
                    distance_m=context['phases']['I09-06']['evidence']['target_distance_m'],
                    phases={phase['id']: phase['complete'] for phase in snap['phases']}))
                if runtime.finished:
                    break
        before_freeze = runtime.snapshot()
        assert runtime.finished and before_freeze['finish_reason'] == 'completed', before_freeze
        assert before_freeze['terminal'] and before_freeze['ready_to_finish']
        assert all(p['complete'] for p in before_freeze['phases'])
        assert checkpoints[-1]['distance_m'] <= .2
        assert runtime.last_observation['phases']['I09-06']['evidence']['required_hold_seconds'] == 0
        runtime.mark_execution_frozen()
        assert runtime.snapshot()['execution_frozen'] is True
        frozen_time = env.data.time
        for _ in range(10):
            if not runtime.finished:
                env.step()
            runtime.tick(force=True)
        assert env.data.time == frozen_time
        report['runtime_replay'] = dict(
            passed=True, checkpoints=checkpoints, before_freeze=before_freeze,
            final=runtime.snapshot(), final_observation=runtime.last_observation,
            final_velocity_mps=observer.replay_states['F05']['v'],
            synthetic_finished_gate_prevents_physics=True)
        trace_status = runtime.quality_writer.close({'validation_fixture': True, 'finished': True})
        assert trace_status['complete'], trace_status
    report['historical_episode_unchanged'] = previous_digest == sha(episode_file)
    assert report['historical_episode_unchanged']
    report['all_passed'] = True
    (OUT/'validation_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(dict(all_passed=True, checks=list(report['checks']),
        completed_at=report['runtime_replay']['final_observation']['sim_time'],
        output=str(OUT/'validation_report.json')), ensure_ascii=False))


if __name__ == '__main__':
    main()
