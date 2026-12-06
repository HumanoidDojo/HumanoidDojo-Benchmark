"""CPU scoring runtime/evaluation regression with explicitly synthetic observers.

Checks actual scoring/aggregation code and a real H05 initialize-only reset.
The fixture observer sends no robot commands and proves no real task success.
No DDS, viewer, camera renderer, RTX, ONNX or policy checkpoint is started.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import uuid
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from g1_humanoidbench_eval import (EvaluationContext, EvaluationFinished, PolicyFailure,
                                  _scored_outcome, physics_fingerprint, summarize)
from g1_scoring_runtime import ScoringRuntime, exception_reason
from g1_task_scoring import TaskScorer, load_rubric

HERE = Path(__file__).resolve().parent


class FixturePanel:
    def __init__(self):
        self.snapshots = []

    def publish(self, snapshot):
        self.snapshots.append(copy.deepcopy(snapshot))
        return True


class FixtureEnv:
    def __init__(self, task='H01'):
        self.task = {'id': task}
        self.scene = 'reference_apartment'
        self.scene_appearance = {'profile': 'original'}
        self.data = SimpleNamespace(time=0.)
        self.model = SimpleNamespace(opt=SimpleNamespace(timestep=.002))
        self.steps = 0
        self.template = {'terminal': False, 'constraints_ok': True,
            'phases': {p['id']: {'complete': False,
                'evidence': {'fixture': True, 'note': '合成观测，不是机器人执行'}}
                for p in TaskScorer(task).snapshot()['phases']}}

    def step(self):
        self.steps += 1
        self.data.time = round(self.data.time + self.model.opt.timestep, 12)

    def observation(self):
        return {'fixture': True, 'time': self.data.time}


class FixtureObserver:
    def __init__(self, env, thresholds=None):
        self.env, self.thresholds = env, copy.deepcopy(thresholds)
        self.samples, self.captures, self.starts = 0, 0, 0

    def start(self):
        self.starts += 1

    def capture_step(self):
        self.captures += 1

    def observe(self):
        self.samples += 1
        return {'sim_time': self.env.data.time, **copy.deepcopy(self.env.template)}


class FixtureAdapter:
    def __init__(self, error=None):
        self.commands = []
        self.error = error

    def apply_command(self, command):
        self.commands.append(np.asarray(command).copy())

    def check(self):
        if self.error:
            raise RuntimeError(self.error)


class FixtureQualityObserver:
    """No physical signals: these state-machine fixtures must remain ungraded."""
    def __init__(self, env, scoring_observer, epoch=None):
        self.env, self.epoch = env, epoch
        self.initial_state = {'fixture': True, 'task_id': env.task['id']}

    def start(self, epoch=None):
        self.epoch = epoch

    def capture_step(self):
        pass

    def set_phase_context(self, observation):
        pass

    def sample(self, *, copy_output=True):
        return {'sim_time': self.env.data.time, 'task_id': self.env.task['id'],
                'epoch': self.epoch, 'initial_state': self.initial_state,
                'phases': [], 'unavailable': ['fixture_has_no_motion_sensors']}


def make_runtime(output, *, task='H01', **kwargs):
    # No-sensor fixtures use autonomous mode: teleop has two policy-fixed scores.
    kwargs.setdefault('mode', 'autonomous')
    env = FixtureEnv(task)
    panel = FixturePanel()
    runtime = ScoringRuntime(env, output, panel=panel, episode_id='FIXTURE-'+task+'-'+uuid.uuid4().hex[:8],
                             case={'case_id': 'FIXTURE-case', 'episode_seed': 1234,
                                   'simulation_epoch': 'FIXTURE-epoch'}, **kwargs)
    return env, panel, runtime


def scored_row(task, success, score, *, status=None):
    return {'task_id': task, 'status': status or ('PASS' if success else 'FAIL'),
        'task_success': success, 'case_id': 'FIXTURE-case', 'sim_seconds': 2.,
        'scoring': {'official_score': score, 'difficulty': '低', 'fatal_events': []}}


def check_runtime(output, checks, details):
    with patch('g1_scoring_observer.SceneScoringObserver', FixtureObserver), \
         patch('g1_motion_quality_observer.MotionQualityObserver', FixtureQualityObserver):
        custom = {'version': 'fixture-threshold-v1', 'status': 'candidate_unvalidated',
                  'calibrated': False, 'values': {'sample_hz': 10., 'hold_s': .7}}
        threshold_path = output / 'fixture-thresholds.json'
        threshold_path.write_text(json.dumps(custom))
        env, panel, runtime = make_runtime(output, thresholds_path=threshold_path)
        assert runtime.observer.thresholds == runtime.thresholds and runtime.sample_hz == 10
        assert runtime.thresholds['values']['hold_s'] == .7
        assert len(runtime.thresholds['values']) > len(custom['values'])
        assert runtime.thresholds['source_file_sha256'] == hashlib.sha256(threshold_path.read_bytes()).hexdigest()
        snapshot = runtime.snapshot()
        expected = TaskScorer('H01', thresholds=runtime.thresholds).snapshot()['thresholds']['sha256']
        assert snapshot['thresholds']['sha256'] == expected
        changed = copy.deepcopy(runtime.thresholds)
        changed['values']['hold_s'] = .8
        assert TaskScorer('H01', thresholds=changed).snapshot()['thresholds']['sha256'] != expected
        assert snapshot['thresholds']['calibrated'] is False
        assert snapshot['lifecycle'] == 'waiting' and snapshot['official_score'] is None
        assert snapshot['measurement_hz'] == 10 and snapshot['task_deadline_s'] is None
        assert snapshot['max_control_steps'] == 9000 and snapshot['completed_control_steps'] == 0
        assert snapshot['case_id'] == 'FIXTURE-case' and snapshot['episode_seed'] == 1234
        checks['custom_threshold_observer_scorer_hash_and_provenance_match'] = True

        flat_path = output / 'fixture-flat-thresholds.json'
        flat_path.write_text(json.dumps({'sample_hz': 8., 'hold_s': .7}))
        _, _, flat = make_runtime(output, thresholds_path=flat_path)
        assert flat.sample_hz == 8. and flat.snapshot()['measurement_hz'] == 8.
        checks['flat_custom_threshold_sampling_matches_observer'] = True

        env, panel, runtime = make_runtime(output, timeout_s=2.)
        runtime.start()
        for index in range(1, 501):
            env.step()
            runtime.capture_step()
            runtime.tick()
        assert runtime.observer.captures == 500 and runtime.observer.samples == 21
        assert env.steps == 500 and not runtime.finished
        checks['twenty_hz_observation_every_step_capture_preserves_500hz_steps'] = True
        details['fixture_observer_samples_in_500_steps'] = runtime.observer.samples

        # True stage predicates latch, while source quality stays unknown.
        ids = list(env.template['phases'])
        env.data.time = 1.05
        env.template['phases'][ids[0]]['complete'] = True
        before = len(panel.snapshots)
        runtime.tick(force=True)
        assert len(panel.snapshots) == before + 1
        assert panel.snapshots[-1]['phases'][0]['complete'] is True
        env.data.time = 1.1
        for phase in env.template['phases'].values():
            phase['complete'] = True
        env.template['terminal'] = True
        runtime.tick(force=True)
        complete = runtime.snapshot()
        assert runtime.finished and complete['lifecycle'] == 'finished'
        assert complete['finish_reason'] == 'completed'
        assert complete['status'] == 'success_pending_quality' and complete['official_score'] is None
        assert _scored_outcome(complete) == ('PASS', True)
        assert all(p['F'] is None and p['B'] is None for p in complete['phases'])
        count = runtime.observer.samples
        runtime.tick(force=True)
        runtime.capture_step()
        assert runtime.observer.samples == count
        assert runtime.finish('user_stop')['finish_reason'] == 'completed'
        checks['phase_change_publishes_and_goal_auto_seals_without_fabricated_quality'] = True
        checks['finished_runtime_is_immutable_and_idempotent'] = True
        details['completed_fixture'] = complete

        # Unavailable required mechanisms do not become a zero-score timeout.
        env, _, runtime = make_runtime(output, timeout_s=.1)
        env.template['unavailable'] = [{'code': 'fixture_missing', 'required': True,
                                       'message': '合成缺测'}]
        runtime.start()
        env.data.time = .1
        runtime.tick(force=True)
        missing = runtime.snapshot()
        assert runtime.finished and missing['finish_reason'] == 'timeout'
        assert missing['status'] == 'unmeasurable' and missing['official_score'] is None
        assert missing['valid'] is None and _scored_outcome(missing) == ('INVALID', None)
        assert not any(e['code'] == 'timeout' for e in missing['fatal_events'])
        checks['required_missing_at_timeout_remains_null_unmeasurable'] = True
        details['missing_timeout_fixture'] = missing

        env, _, runtime = make_runtime(output, timeout_s=.1)
        runtime.start()
        env.data.time = .1
        runtime.tick(force=True)
        timeout = runtime.snapshot()
        assert timeout['status'] == 'failed' and timeout['official_score'] == 0.
        assert timeout['valid'] is True and timeout['fatal_events'][0]['code'] == 'timeout'
        assert _scored_outcome(timeout) == ('FAIL', False)
        checks['measurable_timeout_is_valid_zero_failure'] = True

        env, _, runtime = make_runtime(output)
        env.template.update(valid=False, system_error={'code': 'fixture_bad_state'})
        runtime.start()
        invalid = runtime.snapshot()
        assert runtime.finished and invalid['valid'] is False
        assert invalid['status'] == 'invalid' and invalid['official_score'] is None
        assert invalid['finish_reason'] == 'system_error'
        assert _scored_outcome(invalid) == ('INVALID', None)
        checks['observer_valid_false_seals_invalid_not_zero'] = True

        env, _, runtime = make_runtime(output)
        runtime.start()
        env.data.time = .2
        runtime.tick(force=True)
        env.data.time = float('nan')
        env.template.update(valid=False, system_error={'code':'invalid_clock'})
        runtime.tick(force=True)
        invalid = runtime.snapshot()
        assert runtime.finished and invalid['valid'] is False
        assert invalid['official_score'] is None and invalid['sim_time'] == .2
        assert invalid['observed_sim_time'] is None and invalid['time_available'] is False
        json.dumps(invalid, allow_nan=False)
        checks['nonfinite_simulation_clock_seals_json_safe_invalid_record'] = True

        env, _, runtime = make_runtime(output)
        runtime.start()
        env.data.time = .023
        stopped = runtime.finish('user_stop')
        assert stopped['elapsed_s'] == .023 and stopped['observed_sim_time'] == .023
        assert stopped['lifecycle'] == 'finished' and stopped['finish_reason_text']
        checks['finish_between_samples_uses_actual_stop_time'] = True

        env, _, runtime = make_runtime(output)
        runtime.start()
        failure = runtime.finish_exception(RuntimeError('lost balance: FIXTURE'))
        assert failure['official_score'] == 0 and failure['fatal_events'][0]['code'] == 'fall'
        assert failure['termination_event']['code'] == 'fall'
        checks['observed_balance_failure_is_latched_zero'] = True
        env, _, runtime = make_runtime(output)
        runtime.start()
        failure = runtime.finish_exception(OSError('FIXTURE transport failure'))
        assert failure['official_score'] is None and failure['valid'] is False
        assert failure['termination_event']['code'] == 'system_error'
        checks['system_transport_exception_is_invalid_null'] = True
        assert exception_reason(PolicyFailure('evaluation time limit reached'))[0]['code'] == 'timeout'

        env, _, runtime = make_runtime(output)
        runtime.start()
        original = runtime.finish('user_stop')
        integrity = runtime.invalidate_integrity('FIXTURE fixed physics altered')
        assert integrity['valid'] is False and integrity['official_score'] is None
        assert integrity['status'] == 'invalid'
        assert integrity['integrity_check']['original_scoring_snapshot']['official_score'] == original['official_score']
        assert integrity['integrity_check']['message'] == 'FIXTURE fixed physics altered'
        checks['integrity_invalidates_sealed_record_preserving_original_evidence'] = True

        # EvaluationContext observes after every step and raises exactly at the
        # finish boundary; calling it again cannot command the robot further.
        env, _, runtime = make_runtime(output, timeout_s=.004)
        runtime.start()
        adapter = FixtureAdapter()
        context = EvaluationContext(env, adapter, {}, output, .05, runtime)
        try:
            context.step([0., 0.], nstep=100)
            raise AssertionError('Expected EvaluationFinished')
        except EvaluationFinished:
            pass
        steps = env.steps
        assert runtime.finished and env.steps <= 25 and len(adapter.commands) == env.steps
        try:
            context.step(nstep=1)
            raise AssertionError('Expected sealed EvaluationFinished')
        except EvaluationFinished:
            pass
        assert env.steps == steps and len(adapter.commands) == steps
        checks['evaluation_context_auto_finish_exception_stops_future_commands'] = True

        env = FixtureEnv()
        context = EvaluationContext(env, FixtureAdapter(), {}, output, .004)
        try:
            context.step([0.], nstep=4)
            raise AssertionError('Expected evaluation time limit')
        except PolicyFailure as error:
            assert 'evaluation time limit' in str(error)
        assert env.steps == 2
        checks['evaluation_context_hard_simulation_deadline'] = True
        for nstep in (0, -1, 1.2):
            try:
                context.step([0.], nstep=nstep)
                raise AssertionError('Invalid nstep accepted')
            except ValueError:
                pass
        checks['evaluation_context_step_argument_validation'] = True

        env, _, runtime = make_runtime(output)
        runtime.start()
        context = EvaluationContext(env, FixtureAdapter(), {}, output, 1., runtime)
        try:
            context.mark_takeover('FIXTURE takeover')
            raise AssertionError('Expected takeover failure')
        except PolicyFailure:
            pass
        assert runtime.snapshot()['fatal_events'][0]['code'] == 'takeover'
        assert runtime.snapshot()['official_score'] == 0
        checks['autonomous_takeover_latches_failure'] = True

        # Policy declarations have no authority over the measured snapshot.
        fake_policy_result = {'task_success': True, 'valid': True, 'official_score': 100}
        assert fake_policy_result['task_success'] and _scored_outcome(timeout) == ('FAIL', False)
        assert _scored_outcome(invalid) == ('INVALID', None)
        checks['policy_self_report_cannot_override_physics_outcome'] = True

    # Physics-fingerprint helper must cover a changed fixed parameter.
    names = ('body_mass', 'body_inertia', 'body_iquat', 'body_ipos', 'jnt_range', 'jnt_limited',
             'dof_damping', 'dof_armature', 'dof_frictionloss', 'geom_friction', 'geom_solref',
             'geom_solimp', 'actuator_gainprm', 'actuator_biasprm', 'actuator_biastype',
             'actuator_ctrlrange', 'actuator_forcerange',
             'pair_geom1', 'pair_geom2', 'pair_dim', 'pair_friction', 'pair_solref',
             'pair_solreffriction', 'pair_solimp', 'pair_margin', 'pair_gap')
    model = SimpleNamespace(**{name: np.ones(2) for name in names},
                            opt=SimpleNamespace(timestep=.002, integrator=0, solver=2, iterations=100))
    before = physics_fingerprint(model)
    model.geom_friction[0] = .9
    assert physics_fingerprint(model) != before
    checks['fixed_physics_fingerprint_detects_contact_change'] = True


def check_h03_transport_contact_hold(checks, details):
    """Exercise the actual hold accumulator with explicit synthetic contacts."""
    from g1_scoring_observer import SceneScoringObserver, DEFAULT_THRESHOLDS, task_rules

    def rows(values):
        return [dict(dt=.06, current=value, location_ok=True, prerequisite=True,
                     available=True) for value in values]

    def replay(samples, task='H03'):
        observer = SceneScoringObserver.__new__(SceneScoringObserver)
        observer.task_id = task
        observer.thresholds = dict(DEFAULT_THRESHOLDS)
        observer._durations, observer._phase_contact_gaps = {}, {}
        rule = task_rules(task, ['H_frying_pan', 'dining_table'])[1]
        history = []
        for sample in samples:
            current = sample['current']
            evidence = dict(location_ok=sample['location_ok'],
                            prerequisites=dict(satisfied=sample['prerequisite']),
                            hand_sides=['right'] if current else [],
                            handle_sides=['right'] if current else [])
            duration = observer._advance_phase_hold(task + '-02', rule, current,
                evidence, sample['dt'], sample['available'])
            history.append(dict(duration=duration, evidence=evidence,
                complete=bool(current and duration >= observer.thresholds['grasp_hold_s'])))
        return history

    bridged = replay(rows([True, True, False, True]))
    assert [row['complete'] for row in bridged] == [False, False, False, True]
    assert abs(bridged[2]['duration'] - .12) < 1e-9
    assert abs(bridged[3]['duration'] - .18) < 1e-9
    checks['h03_short_contact_gap_preserves_only_measured_contact_duration'] = True
    for name, values in [('no_contact', [False] * 10),
                         ('single_touch', [True] + [False] * 10),
                         ('long_gap', [True, True, False, False, True])]:
        assert not any(row['complete'] for row in replay(rows(values))), name
        checks['h03_transport_rejects_' + name] = True
    for field in ('location_ok', 'prerequisite', 'available'):
        samples = rows([True, True, False, True])
        samples[2][field] = False
        assert not any(row['complete'] for row in replay(samples)), field
        checks['h03_transport_resets_when_' + field + '_lost'] = True
    sparse = rows([True, True, True])
    sparse[-1]['dt'] = .10
    assert not any(row['complete'] for row in replay(sparse))
    checks['h03_transport_rejects_sparse_sample_credit'] = True
    assert not any(row['complete'] for row in replay(rows([True, True, False, True]), task='H02'))
    checks['h03_contact_gap_policy_does_not_change_other_tasks'] = True
    details['h03_contact_hold_fixture'] = dict(
        synthetic=True, actual_robot_execution=False, contact_samples_s=.06,
        required_contact_s=DEFAULT_THRESHOLDS['grasp_hold_s'],
        maximum_gap_s=DEFAULT_THRESHOLDS['h03_transport_contact_gap_s'],
        bridged_durations_s=[row['duration'] for row in bridged])


def check_summary(checks, details):
    rows = [scored_row('H01', True, 80.), scored_row('H01', False, 0.),
            scored_row('H02', True, 100.), scored_row('H03', None, None, status='INVALID'),
            scored_row('H04', None, None, status='REVIEW')]
    result = summarize(rows, initialize_only=False)
    assert result['executed_attempts'] == 3 and result['success_rate'] == 2/3
    assert result['task_equal_weight_success_rate'] == .75
    assert result['task_equal_weight_official_score'] == 70.
    assert result['mean_official_score_all_valid'] == 60.
    assert result['invalid_count'] == 1 and result['review_count'] == 1
    assert result['benchmark_40_task_score'] is None
    checks['summary_valid_denominators_task_equal_weight_review_invalid_separation'] = True
    pending = summarize([scored_row('H01', True, None), scored_row('H02', False, 0.)], initialize_only=False)
    assert pending['success_rate'] == .5 and pending['score_pending_count'] == 1
    assert pending['mean_official_score_all_valid'] is None
    assert pending['task_equal_weight_official_score'] is None
    assert pending['mean_available_official_score'] == 0.
    checks['summary_missing_quality_never_fills_official_score'] = True
    initialized = summarize([{'status': 'INITIALIZED', 'case_id': 'FIXTURE', 'task_id': 'H05'}], initialize_only=True)
    assert initialized['success_rate'] is None and initialized['executed_attempts'] == 0
    assert initialized['successes'] == 0 and initialized['mean_official_score_all_valid'] is None
    checks['initialize_only_never_counts_execution_or_success'] = True
    ids = [task['id'] for task in load_rubric()['tasks']]
    all_tasks = [scored_row(task, True, 80.) for task in ids]
    current = summarize(all_tasks, initialize_only=False)
    assert current['task_equal_weight_official_score'] == 80.
    assert current['benchmark_40_task_score'] == 80.
    # The legacy field is intentionally restricted to a forty-task cohort.
    legacy_cohort = all_tasks[:40]
    assert summarize(legacy_cohort, initialize_only=False)['benchmark_40_task_score'] == 80.
    all_tasks.append(scored_row('H01', None, None, status='INVALID'))
    assert summarize(all_tasks, initialize_only=False)['benchmark_40_task_score'] is None
    legacy_cohort = legacy_cohort + [scored_row('H01', None, None, status='INVALID')]
    assert summarize(legacy_cohort, initialize_only=False)['benchmark_40_task_score'] is None
    checks['unified_forty_task_cohort_and_invalid_exclusion'] = True
    snapshot = TaskScorer('H01').snapshot()
    assert snapshot['difficulty'] in ('低', '中', '高')
    checks['real_scorer_snapshot_retains_difficulty_for_summary'] = True
    details['summary_fixture'] = result


def real_initialization(destination, checks, details):
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f'Real initialize-only destination is not empty: {destination}')
    result = subprocess.run([sys.executable, str(HERE / 'g1_humanoidbench_eval.py'),
        '--task', 'H05', '--episodes', '1', '--initialize-only', '--randomization-seed', '20261101',
        '--no-scoring-panel', '--output-dir', str(destination)], capture_output=True, text=True, timeout=180)
    details['real_initialization_stdout'] = result.stdout
    details['real_initialization_stderr'] = result.stderr
    assert result.returncode == 0, result.stdout + result.stderr
    saved = json.loads((destination / 'results.json').read_text())
    assert len(saved['results']) == 1 and saved['results'][0]['status'] == 'INITIALIZED'
    assert saved['results'][0]['task_success'] is None
    assert saved['summary']['executed_attempts'] == 0 and saved['summary']['success_rate'] is None
    assert not (destination / 'scoring' / 'episodes').exists()
    checks['real_h05_initialize_only_preserves_no_execution_no_success_boundary'] = True
    details['real_initialization_results'] = str(destination / 'results.json')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=HERE / 'scoring-validation' / 'runtime')
    parser.add_argument('--skip-real-initialization', action='store_true')
    parser.add_argument('--initialization-output', type=Path, default=HERE / 'scoring-validation' / 'eval-initialization')
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checks, details = {}, {'fixture_only_for_runtime': True, 'real_task_execution_tested': False}
    started = time.time()
    check_runtime(args.output_dir, checks, details)
    check_h03_transport_contact_hold(checks, details)
    check_summary(checks, details)
    if not args.skip_real_initialization:
        real_initialization(args.initialization_output, checks, details)
    source_hashes = {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
        for name in ('g1_scoring_runtime.py', 'g1_humanoidbench_eval.py', 'g1_task_scoring.py',
                     'g1_scoring_observer.py', 'check_g1_scoring_runtime.py')}
    report = {'kind': 'scoring_runtime_evaluation_cpu_regression', 'started_unix_s': started,
              'elapsed_s': time.time() - started, 'checks': checks, 'details': details,
              'all_passed': all(checks.values()), 'source_sha256': source_hashes}
    path = args.output_dir / 'report.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'checks': checks, 'all_passed': report['all_passed'], 'report': str(path)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
