"""Audit I09's relocated goal against a saved real physical observation.

Scope: not a physics or controller replay. The historical final observation is
read only. Current production _evaluate/_push/_terminal_evaluate/hold helpers
re-evaluate its saved geometry, speed, support, release and control evidence,
then production TaskScorer and ScoringRuntime consume a 20-Hz synthetic hold.
The empty quality sensor deliberately cannot award demonstration quality.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import uuid

import numpy as np

ROOT = Path('/home/wbc/projects/humanoidbench')
TOOLS = Path('/home/wbc/BenchMark/robocasa-tools')
RUN = TOOLS / 'g1-humanoidbench-teleop/factory_I09_20261124_134059_1ecb25'
EPISODE_ID = '8e5b7d240b0548fa85a15feae3e16ae8'
EPISODE = RUN / f'scoring/episodes/{EPISODE_ID}.json'
TRACE = RUN / f'scoring/motion_quality/{EPISODE_ID}/trace.jsonl'
OUT = ROOT / 'artifacts/i09_parking_goal_20261124'
sys.dont_write_bytecode = True
sys.path[:0] = [str(TOOLS), str(ROOT)]

from g1_scoring_observer import SceneScoringObserver, task_rules
from g1_scoring_runtime import ScoringRuntime
from g1_task_scoring import TaskScorer, load_thresholds
from g1_humanoidbench_tasks import spec

CONTEXT = None


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_saved():
    # The final result is a multi-megabyte JSONL record. Seek a bounded suffix
    # to retrieve the immediately preceding full observation without a scan.
    with TRACE.open('rb') as stream:
        stream.seek(max(0, TRACE.stat().st_size - 12_000_000))
        stream.readline()
        lines = stream.readlines()
    contexts = [json.loads(line)['value'] for line in lines
                if line.startswith(b'{"type":"context",')]
    samples = [json.loads(line)['value'] for line in lines
               if line.startswith(b'{"type":"sample",')]
    if not contexts or not samples:
        raise RuntimeError('Final complete context/sample not found in bounded trace suffix')
    return contexts[-1], samples[-1]


class SavedSnapshotObserver(SceneScoringObserver):
    """Production predicates with explicit saved physical inputs.

    _placement and _state read the recorded physical evidence. Geometry and
    contacts are not solved again. Only goal predicates and duration advance.
    """
    def __init__(self, env, thresholds=None):
        self.env, self.d = env, env.data
        self.task, self.task_id = env.task, env.task['id']
        self.thresholds = dict((thresholds or load_thresholds(task_id='I09'))['values'])
        self.objects = list(self.task['objects'])
        self.rules = task_rules(self.task_id, self.objects)
        self.saved = copy.deepcopy(CONTEXT)
        self._hidden_contact_objects = set()
        self._seen = {}
        self.initial = {}
        self._states = {}
        self._durations = {}
        self._terminal_durations = {}
        self._completed = {}
        self._last_observe = None
        self.events = {}
        self.constraints_ok = self.saved['constraints_ok']
        self._system_error = None
        self._placements = {}
        for i, name in enumerate(self.objects):
            phase = self.saved['phases'][f'I09-{min(i + 1, 5):02d}']
            evidence = copy.deepcopy(phase['evidence'])
            if name == 'F05':
                # Upper-deck region center differs by < 0.1 micrometre in
                # old-goal distance from the production full-cart bounds center.
                region = np.asarray(evidence['cargo']['target_region'])
                center = region.mean(axis=0)
                old_goal = np.asarray(evidence['goal_xy'])
                direction = center[:2] - old_goal
                direction /= np.linalg.norm(direction)
                initial = center.copy()
                initial[:2] -= direction * evidence['displacement_m']
            else:
                center = np.asarray(evidence['object_bounds']).mean(axis=0)
                initial = center.copy()
                rule = self.rules[i]
                self._placements[(name, rule['destination'], rule['mode'])] = (
                    bool(evidence['current']), evidence)
            contact = dict(sides=set(evidence['contact_sides']), hands=set(evidence['hand_sides']),
                           handles=set(evidence['handle_sides']), waist=set(evidence['waist_sides']),
                           side_upward_load_n=evidence['side_upward_load_n'], upward_load_bodies=set())
            self._states[name] = dict(center=center, v=evidence['linear_speed_mps'],
                w=evidence['angular_speed_rps'], lift=evidence['lift_m'],
                velocity_available=evidence['velocity_available'], contact=contact)
            self.initial[name] = dict(center=initial)
            self._seen[name] = dict(handle_seen=bool(evidence.get('handle_control_observed', False)),
                                   hand_contact_seen=bool(evidence.get('hand_control_observed', False)))

    def start(self):
        return self

    def capture_step(self):
        pass

    def _state(self, name):
        return self._states[name]

    def _placement(self, name, destination, mode):
        current, evidence = self._placements[(name, destination, mode)]
        # The production placement evidence's current flag captures all
        # original support/release/location/velocity requirements together.
        evidence = copy.deepcopy(evidence)
        for key in ('object', 'current', 'hold_seconds', 'required_hold_seconds', 'predicate', 'sample_hz'):
            evidence.pop(key, None)
        return bool(current), evidence

    def observe(self):
        now = float(self.d.time)
        dt = 0. if self._last_observe is None else now - self._last_observe
        phases = {}
        terminal_evidence = {}
        terminal_checks = []
        for i, rule in enumerate(self.rules, 1):
            pid = f'I09-{i:02d}'
            # Execute production task predicates unchanged.
            current, ev = self._evaluate(rule)
            required = self.thresholds['hold_s'] if rule.get('retain') else self.thresholds['grasp_hold_s']
            self._advance_phase_hold(pid, rule, current, ev, dt, True)
            complete_now = bool(current and self._durations[pid] >= required)
            self._completed[pid] = self._completed.get(pid, False) or complete_now
            complete = complete_now if rule.get('retain') else self._completed[pid]
            ev.update(current=current, hold_seconds=self._durations[pid],
                      required_hold_seconds=required, predicate=rule['kind'], sample_hz=20.)
            phases[pid] = dict(complete=bool(complete), available=True, evidence=ev, reason='')
            if rule.get('retain'):
                terminal_current, terminal_ev = self._terminal_evaluate(rule)
                duration = self._terminal_durations.get(pid, 0.) + dt if terminal_current else 0.
                self._terminal_durations[pid] = duration
                terminal_checks.append(bool(terminal_current and duration >= self.thresholds['hold_s']))
                terminal_ev.update(current=terminal_current, hold_seconds=duration,
                                   required_hold_seconds=self.thresholds['hold_s'])
                terminal_evidence[pid] = terminal_ev
        self._last_observe = now
        return dict(sim_time=now, task_id='I09', phases=phases,
            terminal=bool(terminal_checks and all(terminal_checks)), terminal_available=True,
            terminal_evidence=terminal_evidence, constraints_ok=self.constraints_ok,
            fatal_events=[], unavailable=copy.deepcopy(self.saved['unavailable']),
            metrics=dict(validation_scope='saved_physical_snapshot_and_synthetic_hold',
                         saved_sim_time_s=self.saved['sim_time'], dt_s=dt, sample_hz=20.))


class EmptyQualityObserver:
    """No fabricated movement/quality measurements in this state-machine check."""
    def __init__(self, env, scoring_observer, epoch=None):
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
                    unavailable=['saved_snapshot_state_machine_has_no_motion_sensors'])


def run_case(name, task, *, shift_xy=(0., 0.), speed=None, cargo=False):
    env = SimpleNamespace(task=copy.deepcopy(task), scene='factory',
        scene_appearance={'profile': 'saved_observation_fixture'},
        data=SimpleNamespace(time=0.), model=SimpleNamespace(opt=SimpleNamespace(timestep=.002)))
    with patch('g1_scoring_observer.SceneScoringObserver', SavedSnapshotObserver), \
         patch('g1_motion_quality_observer.MotionQualityObserver', EmptyQualityObserver):
        runtime = ScoringRuntime(env, OUT/name, episode_id='VALIDATION-I09-'+name+'-'+uuid.uuid4().hex[:8],
                                 defer_sealing=True)
    runtime.observer._states['F05']['center'][:2] += np.asarray(shift_xy)
    if speed is not None:
        runtime.observer._states['F05']['v'] = speed
    if cargo:
        key = ('F12', 'F05', 'upper')
        current, evidence = runtime.observer._placements[key]
        evidence['destination_support'] = False
        runtime.observer._placements[key] = False, evidence
    runtime.start()
    checkpoints = []
    result = None
    for n in range(1, 26):
        env.data.time = round(n * .05, 9)
        result = runtime.tick(force=True)
        snap = runtime.snapshot()
        checkpoints.append(dict(time_s=env.data.time, terminal=snap.get('terminal'),
            phase05=next(p['complete'] for p in snap['phases'] if p['id']=='I09-05'),
            phase06=next(p['complete'] for p in snap['phases'] if p['id']=='I09-06'),
            ready_to_finish=snap.get('ready_to_finish'), finished=runtime.finished,
            execution_frozen=runtime.execution_frozen))
        if runtime.finished:
            break
    before_freeze = runtime.snapshot()
    if runtime.finished:
        frozen_time = env.data.time
        runtime.mark_execution_frozen()
        # Mirror the teleop stop gate: no physics step once runtime.finished.
        calls = 0
        for _ in range(10):
            if not runtime.finished:
                calls += 1
                env.data.time += .002
            runtime.tick(force=True)
        assert calls == 0 and env.data.time == frozen_time
    # Explicitly seal the test-only writer before dropping a runtime; leaving
    # its asynchronous queue alive would hang interpreter shutdown.
    trace_status = runtime.quality_writer.close({'validation_fixture': True,
        'case': name, 'scope': 'saved_snapshot_synthetic_hold',
        'runtime_finished': runtime.finished})
    assert trace_status['complete'], trace_status
    result = dict(checkpoints=checkpoints, before_freeze=before_freeze,
                  final=runtime.snapshot(), observation=runtime.last_observation,
                  controller_stop_gate_scope='synthetic loop mirrors teleop finished guard; no DDS or SONIC launched')
    (OUT/f'{name}.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main():
    global CONTEXT
    OUT.mkdir(parents=True, exist_ok=True)
    episode_before = digest(EPISODE)
    CONTEXT, sample = read_saved()
    history = json.loads(EPISODE.read_text())
    (OUT/'saved_final_physical_observation.json').write_text(
        json.dumps(CONTEXT, ensure_ascii=False, indent=2))
    task = spec('factory', 'I09')
    goal = task['goals']['push']['F05']
    assert 'destination' not in goal
    center = np.asarray(CONTEXT['phases']['I09-06']['evidence']['cargo']['target_region']).mean(axis=0)
    np.testing.assert_allclose(goal['position_xy'], center[:2], atol=1e-12, rtol=0)
    old_goal = CONTEXT['phases']['I09-06']['evidence']['goal_xy']
    recorded_old_distance = CONTEXT['phases']['I09-06']['evidence']['target_distance_m']
    recomputed_old_distance = float(np.linalg.norm(center[:2] - old_goal))
    assert abs(recorded_old_distance - recomputed_old_distance) < 1e-6
    positive = run_case('new_goal_positive', task)
    assert positive['final']['terminal'] and positive['final']['ready_to_finish']
    assert positive['final']['execution_frozen'] and positive['final']['finish_reason']=='completed'
    assert positive['final']['success']
    assert positive['final']['official_score'] is None
    assert not next(x for x in positive['checkpoints'] if x['time_s']==.95)['finished']
    assert positive['checkpoints'][-1]['time_s']==1.
    old_task = copy.deepcopy(task)
    old_task['goals']['push']['F05']['position_xy'] = old_goal
    negative = run_case('old_goal_counterexample', old_task)
    assert not negative['final']['terminal'] and not negative['final']['execution_frozen']
    assert negative['before_freeze']['lifecycle']=='running'
    outside = run_case('outside_radius', task, shift_xy=(.201, 0.))
    assert not outside['final']['terminal'] and not outside['final']['execution_frozen']
    fast = run_case('not_stopped', task, speed=.081)
    assert not fast['final']['terminal'] and not fast['final']['execution_frozen']
    missing_cargo = run_case('cargo_support_lost', task, cargo=True)
    assert not missing_cargo['final']['terminal'] and not missing_cargo['final']['execution_frozen']
    assert digest(EPISODE)==episode_before
    report = dict(status='passed', scope='saved real physical snapshot re-evaluated with production predicates; synthetic repeated 1-second hold and runtime freeze contract',
        actual_physics_replay=False, actual_controller_or_gui_test=False,
        episode_id=EPISODE_ID, saved_sim_time_s=CONTEXT['sim_time'],
        goal_xy=goal['position_xy'], old_goal_xy=old_goal,
        recorded_old_distance_m=recorded_old_distance,
        recomputed_old_distance_m=recomputed_old_distance,
        geometry_center_distance_agreement_m=abs(recorded_old_distance-recomputed_old_distance),
        cart_mass_centroid_xy=sample['objects']['F05']['position'][:2],
        pass_at_hold_s=positive['checkpoints'][-1]['time_s'],
        task_deadline_s=positive['final']['task_deadline_s'],
        historical_episode_unchanged=True, historical_episode_sha256=episode_before,
        historical_finish_reason=history['finish_reason'], historical_execution_frozen=history['execution_frozen'],
        checks=['new_goal_completes_phase05_phase06_terminal_ready_finished_then_frozen',
                '950ms_cannot_finish_and_1000ms_finishes', 'old_goal_does_not_finish',
                '201mm_outside_radius_does_not_finish', '81mm_per_second_does_not_park',
                'cargo_support_loss_does_not_finish', 'frozen_gate_does_not_advance_time',
                'quality_unavailable_is_not_invented', 'history_unchanged'],
        production_sources={name:digest(TOOLS/name) for name in ('g1_scoring_observer.py','g1_scoring_runtime.py','g1_task_scoring.py')})
    (OUT/'validation_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
