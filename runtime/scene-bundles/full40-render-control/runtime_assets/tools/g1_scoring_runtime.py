"""Read-only task scoring shared by teleoperation and policy evaluation.

No motor commands, reset calls or render state changes. Observation is sampled
at 20 Hz; JSON persistence and the Chinese dashboard belong to the panel worker.
"""
from g1_scoring_copy import copy_evidence
import hashlib
import json
import math
from pathlib import Path
import time
import uuid


def terminal_review_ready(snapshot):
    """Freeze proven goals while keeping missing operation history for review."""
    phases = {p['id']: p for p in snapshot.get('phases', [])}
    eligible = (snapshot.get('execution_valid') is True
            and snapshot.get('constraints_ok') is True
            and snapshot.get('terminated') is False
            and snapshot.get('terminal') is True
            and snapshot.get('terminal_available') is True
            and not any(u.get('required', True) for u in snapshot.get('unavailable', [])))
    if not eligible:
        return False
    if snapshot.get('task_id') == 'H02':
        return (phases.get('H02-01', {}).get('complete') is True
            and phases.get('H02-03', {}).get('complete') is True
            and phases.get('H02-02', {}).get('complete') is False)
    if snapshot.get('task_id') == 'H03':
        # A completed grip/lift and stable deposit prove the terminal goal;
        # absent transport history is reviewable, never invented or auto-scored.
        return (phases.get('H03-01', {}).get('complete') is True
            and phases.get('H03-03', {}).get('complete') is True
            and phases.get('H03-02', {}).get('complete') is False)
    if snapshot.get('task_id') in ('R01', 'R02'):
        # A real pickup and stable, released deposit in the designated basket
        # prove the goal even if the held-above interval was too brief to score.
        # Freeze for review without awarding missing transport phase credit.
        task = snapshot['task_id']
        return (phases.get(task + '-01', {}).get('complete') is True
            and phases.get(task + '-03', {}).get('complete') is True
            and phases.get(task + '-02', {}).get('complete') is False)
    if snapshot.get('task_id') == 'R07':
        # Opening and acquiring the designated freezer bottle must be proven.
        # A stable, released deposit at the designated checkout counter ends
        # motion if only the brief held-above stage was missed. Preserve that
        # missing phase and its score for review rather than granting credit.
        return (phases.get('R07-01', {}).get('complete') is True
            and phases.get('R07-02', {}).get('complete') is True
            and phases.get('R07-03', {}).get('complete') is False
            and phases.get('R07-04', {}).get('complete') is True)
    if snapshot.get('task_id') == 'R06':
        # A proven pickup and a released, stable checkout deposit end motion.
        # A brief unrecorded held-above interval keeps its missing phase credit.
        return (phases.get('R06-01', {}).get('complete') is True
            and phases.get('R06-02', {}).get('complete') is True
            and phases.get('R06-03', {}).get('complete') is False
            and phases.get('R06-04', {}).get('complete') is True)
    if snapshot.get('task_id') == 'O09':
        # A real pickup followed by a released, stable seat deposit ends
        # motion even when a brief transport-above interval was not credited.
        # Keep the missing stage for review rather than inventing its score.
        return (phases.get('O09-01', {}).get('complete') is True
            and phases.get('O09-03', {}).get('complete') is True
            and phases.get('O09-02', {}).get('complete') is False)
    if snapshot.get('task_id') == 'H08':
        # A proven stable deposit ends motion even when opening/grasp history
        # is incomplete; preserve missing phase credit and flag manual review.
        return (phases.get('H08-04', {}).get('complete') is True
                and any(phases.get(pid, {}).get('complete') is False
                        for pid in ('H08-01', 'H08-02', 'H08-03')))
    if snapshot.get('task_id') == 'H07':
        final = snapshot.get('terminal_evidence', {}).get('H07-03', {})
        duration, required = final.get('hold_seconds'), final.get('required_hold_seconds')
        return (phases.get('H07-01', {}).get('complete') is True
                and any(phases.get(pid, {}).get('complete') is False for pid in ('H07-02', 'H07-03'))
                and final.get('current') is True and final.get('stable') is True
                and final.get('velocity_available') is True
                and isinstance(duration, (float, int)) and math.isfinite(duration)
                and isinstance(required, (float, int)) and math.isfinite(required)
                and required > 0 and duration >= required)
    if snapshot.get('task_id') == 'I10':
        # A proven pickup and the designated lower carton bearing the released
        # carton for the required duration end motion. Missing intervening
        # operation history remains missing and is reviewed, never auto-scored.
        final = snapshot.get('terminal_evidence', {}).get('I10-03', {})
        duration, required = final.get('hold_seconds'), final.get('required_hold_seconds')
        return (phases.get('I10-01', {}).get('complete') is True
                and any(phases.get(f'I10-{i:02d}', {}).get('complete') is False
                        for i in range(2, 4))
                and final.get('current') is True
                and final.get('location_ok') is True
                and final.get('released') is True
                and final.get('destination_support') is True
                and final.get('velocity_available') is True
                and isinstance(duration, (float, int)) and math.isfinite(duration)
                and isinstance(required, (float, int)) and math.isfinite(required)
                and required > 0 and duration >= required)
    return False


def resolve_scoring_timeout(task_id, timeout_s=None):
    """Resolve the fixed task deadline; explicit CLI/API values take priority."""
    value = (300. if task_id == 'I09' else 180.) if timeout_s is None else float(timeout_s)
    if not math.isfinite(value) or value <= 0:
        raise ValueError('Task deadline must be positive and finite')
    return value



def resolve_execution_limits(max_control_steps=None, max_sim_seconds=None, scoring_timeout=None):
    """Default to 9000 counted 50Hz intervals; explicit seconds select legacy mode."""
    seconds = [x for x in (max_sim_seconds, scoring_timeout) if x is not None]
    if max_control_steps is not None and seconds:
        raise ValueError('Choose control steps OR legacy seconds, not both')
    if seconds:
        if any(isinstance(x, bool) or not math.isfinite(float(x)) or float(x) <= 0 for x in seconds):
            raise ValueError('Legacy time limits must be positive and finite')
        limit = min(map(float, seconds))
        return dict(max_control_steps=None, max_sim_seconds=limit, scoring_timeout=limit, limit_mode='sim_seconds')
    steps = 9000 if max_control_steps is None else max_control_steps
    if type(steps) is not int or steps <= 0:
        raise ValueError('max_control_steps must be a positive integer')
    return dict(max_control_steps=steps, max_sim_seconds=None, scoring_timeout=None, limit_mode='control_steps')

def add_scoring_arguments(parser):
    import argparse
    parser.add_argument('--scoring-panel', action=argparse.BooleanOptionalAction, default=True,
                        help='Serve the local Chinese task score/failure dashboard (scoring always recorded)')
    parser.add_argument('--scoring-port', type=int, default=0,
                        help='Loopback score dashboard port; 0 selects a free port')
    parser.add_argument('--scoring-open-browser', action='store_true',
                        help='Open the score dashboard in the default browser')
    parser.add_argument('--scoring-thresholds', type=Path,
                        help='Versioned, fixed scoring thresholds JSON; defaults to documented calibration candidates')
    parser.add_argument('--motion-quality-config', type=Path,
                        help='Versioned automatic motion-quality thresholds JSON')
    parser.add_argument('--quality-reference', type=Path,
                        default=Path(__file__).resolve().parent/'datasets',
                        help='Collected dataset/reference directory for autonomous path/time comparison')
    parser.add_argument('--max-control-steps', type=int, help='Completed 50Hz control intervals per episode (default: 9000)')
    parser.add_argument('--scoring-timeout', type=float,
                        help='Legacy explicit time limit; omitted means 9000 control steps')


def exception_reason(error):
    """Separate observed robot failure from invalid system/transport failures."""
    message = str(error)
    if 'lost balance' in message:
        return {'code': 'fall', 'message': '机器人失去平衡，触发现有安全停止',
                'evidence': {'exception': message}}, False
    if 'evaluation time limit' in message or 'scoring time limit' in message:
        return {'code': 'timeout', 'message': '超过本回合固定任务截止时间',
                'evidence': {'exception': message}}, False
    return {'code': 'system_error', 'message': '系统或测量异常，本回合单列无效',
            'evidence': {'exception_type': type(error).__name__, 'exception': message}}, True


class ScoringRuntime:
    def __init__(self, env, output_dir, *, panel=None, mode='teleop', thresholds_path=None,
                 timeout_s=None, episode_id=None, case=None,
                 motion_quality_config=None, quality_reference=None, quality_reference_bank=None,
                 defer_sealing=False, max_control_steps=None):
        from g1_factory_scoring_backend import module
        scoring = module('g1_task_scoring', env.scene, env.task['id'])
        TaskScorer, load_thresholds = scoring.TaskScorer, scoring.load_thresholds
        SceneScoringObserver = module('g1_scoring_observer', env.scene, env.task['id']).SceneScoringObserver
        self.env, self.output_dir, self.panel = env, Path(output_dir), panel
        self.auto_finish_on_success = env.task.get('auto_finish_on_success', True)
        if not isinstance(self.auto_finish_on_success, bool):
            raise ValueError('auto_finish_on_success must be a boolean')
        limits = resolve_execution_limits(max_control_steps, scoring_timeout=timeout_s)
        self.mode, self.timeout_s = mode, limits['scoring_timeout']
        self.max_control_steps = limits['max_control_steps']
        self.completed_control_steps = self.captured_physics_steps = 0
        self.control_substeps = None
        if self.max_control_steps is not None:
            dt = float(env.model.opt.timestep)
            if not math.isfinite(dt) or dt <= 0:
                raise ValueError('Physics timestep must be positive and finite')
            self.control_substeps = round(.02 / dt)
            if self.control_substeps < 1 or not math.isclose(self.control_substeps * dt, .02, rel_tol=1e-9):
                raise ValueError('Physics timestep must exactly divide a 50Hz control interval')
        self.episode_id = episode_id or uuid.uuid4().hex
        self.case = copy_evidence(case or {})
        self.thresholds = load_thresholds(task_id=env.task['id'])
        if thresholds_path:
            raw = Path(thresholds_path).read_bytes()
            custom = json.loads(raw)
            effective = dict(self.thresholds['values'])
            effective.update(custom.get('values', custom))
            if 'values' in custom:
                self.thresholds.update(custom)
            self.thresholds['values'] = effective
            self.thresholds['source_file_sha256'] = hashlib.sha256(raw).hexdigest()
        self.scorer = TaskScorer(env.task['id'], mode=mode, thresholds=self.thresholds)
        self.sample_hz = float(self.thresholds.get('values', self.thresholds).get('sample_hz', 20.))
        self.observer = SceneScoringObserver(env, thresholds=self.thresholds)
        self.observer.start()
        # R06's weak basket support points are consumed by 100-Hz quality and
        # 20-Hz placement readers, which materialize a complete same-step
        # snapshot. All thresholded contact/safety events stay at physics Hz.
        self.observer.defer_weak_support = env.task['id'] == 'R06'
        MotionQualityObserver = module('g1_motion_quality_observer', env.scene, env.task['id']).MotionQualityObserver
        self.quality_observer = MotionQualityObserver(env, self.observer, epoch=self.episode_id)
        self.motion_quality_config = motion_quality_config
        self.quality_reference_path = quality_reference
        self.quality_reference_bank = copy_evidence(quality_reference_bank)
        self.quality_engine = self.quality_writer = None
        self.quality_snapshot = {}
        self.quality_artifacts = {}
        self.next_quality_sample = -float('inf')
        self.last_quality_time = None
        self.quality_control_mode = None
        self.quality_settling_until = -float('inf')
        self.quality_settling_reason = None
        self.quality_folder = self.output_dir/'scoring/motion_quality'/self.episode_id
        self.active = False
        self.finished = False
        self.execution_frozen = False
        self.frozen_reason = None
        self.frozen_sim_time = None
        self.defer_sealing = defer_sealing
        self.quality_sealed = False
        self.started_at = None
        self.next_observation = self.next_publish = -float('inf')
        self.last_observation = {}
        self.termination_event = None
        self.last_signature = None
        self.integrity_result = None
        self.timings = {'samples': 0, 'total_s': 0., 'max_s': 0.}
        self.quality_timings = {'samples': 0, 'total_s': 0., 'max_s': 0.}
        self.publish(force=True)

    def start(self):
        if self.active or self.finished:
            return
        self.started_at = float(self.env.data.time)
        self.scorer.start(self.started_at)
        self.active = True
        self.quality_observer.start(epoch=self.episode_id)
        self.tick(force=True)

    def capture_step(self):
        if self.active and not self.finished:
            # Contract: called exactly once after each actual env.step().
            self.captured_physics_steps += 1
            if self.control_substeps is not None:
                self.completed_control_steps = self.captured_physics_steps // self.control_substeps
            capture = getattr(self.observer, 'capture_step', None)
            if capture:
                capture()
            if not getattr(self.observer, '_system_error', None):
                self.quality_observer.capture_step()
                self._quality_sample()
            result = self._finish_captured_failure()
            if (not self.finished and self.max_control_steps is not None and
                    self.completed_control_steps >= self.max_control_steps):
                return self.tick(force=True)
            return result

    def _finish_captured_failure(self):
        """Consume already-latched safety evidence before another physics step.

        This is a small gate over the observer's existing per-step caches; it
        does not rescan geometry or treat recoverable deviations as failures.
        Geometric task predicates retain their normal observation cadence.
        """
        now = float(self.env.data.time)
        system_error = getattr(self.observer, '_system_error', None)
        events = getattr(self.observer, 'events', {})
        fatal_events = list(events.values()) if isinstance(events, dict) else list(events)
        constraints_ok = getattr(self.observer, 'constraints_ok', None)
        invalid = bool(system_error) or not math.isfinite(now)
        timeout = self.timeout_s is not None and math.isfinite(now) and now-self.started_at >= self.timeout_s-1e-9
        if not (invalid or fatal_events or constraints_ok is False or timeout):
            return None
        observation = copy_evidence(self.last_observation)
        observation.update(sim_time=now, fatal_events=copy_evidence(fatal_events))
        if constraints_ok is not None:
            observation['constraints_ok'] = constraints_ok
        observation['constraint_evidence'] = copy_evidence(getattr(self.observer, 'constraint_evidence', {}))
        if invalid:
            observation.update(valid=False, system_error=copy_evidence(system_error or {
                'code': 'nonfinite_state', 'message': 'MuJoCo 仿真时间出现非有限值'}))
        self.last_observation = observation
        # Preserve the event in the replay trace without inventing another
        # physical sample or invoking the full 20 Hz geometry observation.
        if self.quality_engine is not None and math.isfinite(now):
            self._quality_context(observation)
        self.scorer.update(observation)
        return self.finish('system_error' if invalid else
                           'terminated' if fatal_events or constraints_ok is False else 'timeout',
                           invalid=invalid)

    def set_teleop_control_mode(self, mode):
        """Mode changes come from the same SONIC exchange used by physics."""
        if self.mode != 'teleop' or self.quality_engine is None:
            return
        mode = int(mode)
        if mode in (1, 5) and mode != self.quality_control_mode and self.quality_control_mode != 4:
            duration = self.quality_engine.config.get('teleop_settling', {}).get('follow_entry_s', 2.)
            self.quality_settling_until = max(self.quality_settling_until, float(self.env.data.time)+duration)
            self.quality_settling_reason = 'enter_full_body_follow'
        self.quality_control_mode = mode

    def _annotate_quality_sample(self, sample):
        if (getattr(self.observer, 'events', None)
                or getattr(self.observer, 'constraints_ok', None) is False
                or getattr(self.observer, '_system_error', None)):
            # Keep the measured F/B signals intact. Only the fixed recoverable
            # ledger excludes an occurrence already observed as terminal.
            sample = dict(sample, recoverable_exclusion={
                'active': True, 'reason': 'terminal_failure'})
        if self.mode != 'teleop':
            return sample
        return dict(sample, quality_exclusion=dict(
            active=float(self.env.data.time) < self.quality_settling_until,
            until_sim_time=self.quality_settling_until,
            reason=self.quality_settling_reason, control_mode=self.quality_control_mode,
            metrics=['smoothness', 'contact']))

    def _quality_sample(self):
        now = float(self.env.data.time)
        if self.quality_engine is None or not math.isfinite(now):
            return
        if now+1e-9 < self.next_quality_sample or now == self.last_quality_time:
            return
        started = time.perf_counter()
        sample = self._annotate_quality_sample(self.quality_observer.sample(copy_output=False))
        self.quality_engine.add_sample(sample, copy_context=False)
        self.quality_writer.emit('sample', sample, copy_value=False)
        self.last_quality_time = now
        self.next_quality_sample = now+.01
        elapsed = time.perf_counter()-started
        self.quality_timings['samples'] += 1
        self.quality_timings['total_s'] += elapsed
        self.quality_timings['max_s'] = max(self.quality_timings['max_s'], elapsed)

    def _start_quality(self):
        from g1_factory_scoring_backend import module
        quality = module('g1_motion_quality', self.env.scene, self.env.task['id'])
        load_config, initial_state_from_sample = quality.load_config, quality.initial_state_from_sample
        load_reference_bank, MotionQualityAccumulator = quality.load_reference_bank, quality.MotionQualityAccumulator
        from g1_motion_quality_io import QualityTraceWriter
        config = (copy_evidence(self.motion_quality_config) if isinstance(self.motion_quality_config, dict)
                  else load_config(self.motion_quality_config))
        sample = self.quality_observer.sample(copy_output=False)
        initial_state = initial_state_from_sample(sample)
        reference = None
        if self.mode == 'autonomous':
            reference = ([r for r in self.quality_reference_bank if r.get('task_id') == self.env.task['id']]
                         if self.quality_reference_bank is not None else
                         load_reference_bank(self.quality_reference_path, self.env.task['id'])
                         if self.quality_reference_path else [])
        self.quality_engine = MotionQualityAccumulator(self.env.task['id'], mode=self.mode,
            config=config, reference=reference, initial_state=initial_state)
        if self.mode == 'teleop':
            self.quality_settling_until = float(self.env.data.time)+config.get('teleop_settling', {}).get('startup_s', 2.)
            self.quality_settling_reason = 'calibration_startup'
            sample = self._annotate_quality_sample(sample)
        from g1_factory_scoring_backend import source_path
        self.quality_writer = QualityTraceWriter(self.quality_folder/'trace.jsonl', {
            'schema_version': 'g1-motion-quality-trace-v1', 'task_id': self.env.task['id'],
            'mode': self.mode, 'config': config, 'reference': reference,
            'initial_state': initial_state, 'episode_id': self.episode_id,
            'scene': self.env.scene, 'case': self.case,
            'execution_limit': {'mode': 'control_steps' if self.max_control_steps is not None else 'sim_seconds',
                                'max_control_steps': self.max_control_steps, 'timeout_s': self.timeout_s,
                                'control_rate_hz': 50, 'physics_substeps_per_control': self.control_substeps},
            'scoring_backend': quality.__name__,
            'observer_initial_state': copy_evidence(getattr(self.quality_observer, 'initial_state', None)),
            'source_sha256': {name: hashlib.sha256(source_path(name, self.env.scene, self.env.task['id']).read_bytes()).hexdigest()
                for name in ('g1_scoring_runtime.py', 'g1_humanoidbench_eval.py',
                             'g1_motion_quality.py', 'g1_motion_quality_observer.py',
                             'g1_task_scoring.py', 'g1_scoring_observer.py',
                              'g1_scoring_copy.py', 'g1_motion_quality_io.py',
                              'g1_recoverable_deviations.py', 'g1_equal_quality.py', 'g1_factory_scoring_backend.py')}})
        self.quality_engine.add_sample(sample, copy_context=False)
        self.quality_writer.emit('sample', sample, copy_value=False)
        self.last_quality_time = float(self.env.data.time)
        self.next_quality_sample = self.last_quality_time+.01
        self.quality_timings['samples'] += 1
        self._publish_quality_paths(sealed=False)

    def _quality_context(self, observation):
        self.quality_engine.set_phase_context(observation, sim_time=float(self.env.data.time))
        self.quality_writer.emit('context', observation)

    def _publish_quality_paths(self, *, sealed):
        self.env._motion_quality_capture = {
            'episode_id': self.episode_id, 'task_id': self.env.task['id'],
            'mode': self.mode, 'trace_path': str(self.quality_folder/'trace.jsonl'),
            'result_path': str(self.quality_folder/'result.json'),
            'reference_path': str(self.quality_folder/'reference.json'), 'sealed': sealed}

    def _seal_quality(self):
        if self.quality_writer is None:
            return
        from g1_factory_scoring_backend import module
        build_reference_from_trace = module('g1_motion_quality', self.env.scene, self.env.task['id']).build_reference_from_trace
        from g1_motion_quality_io import atomic_json
        outcome = self._task_rule_snapshot(self.scorer.snapshot())
        outcome['success'] = (outcome.get('execution_valid') is True
            and outcome.get('terminal') is True and outcome.get('constraints_ok') is True
            and not outcome.get('terminated')
            and all(p.get('complete') is True for p in outcome.get('phases', [])))
        evidence = self.quality_writer.close({'outcome': outcome, 'quality': self.quality_snapshot})
        self.quality_artifacts = {'trace': evidence, 'result_path': str(self.quality_folder/'result.json')}
        if not evidence['complete']:
            from g1_factory_scoring_backend import module
            apply_review = module('g1_task_scoring', self.env.scene, self.env.task['id']).apply_review
            self.integrity_result = apply_review(self.scorer.snapshot(), {
                'valid': False, 'reviewer': 'quality_evidence_integrity',
                'note': '自动动作质量证据保存不完整：'+str(evidence.get('error'))})
            self.integrity_result['quality_evidence_error'] = copy_evidence(evidence)
            outcome = self._task_rule_snapshot(copy_evidence(self.integrity_result))
            outcome['success'] = False
        atomic_json(self.quality_folder/'result.json', {
            'episode_id': self.episode_id, 'task_id': self.env.task['id'], 'mode': self.mode,
            'outcome': outcome, 'quality': self.quality_snapshot, 'trace': evidence})
        if evidence['complete'] and self.mode == 'teleop':
            try:
                reference = build_reference_from_trace(self.quality_folder/'trace.jsonl',
                    self.quality_folder/'reference.json', epoch=self.episode_id,
                    collected=False, outcome=outcome)
                self.quality_artifacts['reference_candidate_path'] = str(self.quality_folder/'reference.json')
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.quality_artifacts['reference_error'] = f'{type(exc).__name__}: {exc}'
        self._publish_quality_paths(sealed=evidence['complete'])

    def tick(self, *, force=False):
        if not self.active or self.finished:
            return None
        now = float(self.env.data.time)
        if not force and now+1e-9 < self.next_observation:
            return None
        started = time.perf_counter()
        self.last_observation = self.observer.observe()
        self.quality_observer.set_phase_context(self.last_observation)
        if self.quality_engine is None:
            self._start_quality()
        self._quality_context(self.last_observation)
        self._quality_sample()
        # Copying an ever-growing penalty ledger at 20 Hz can itself overrun
        # SONIC's deadline. Live details are bounded; all measured costs remain
        # exact, and finish()/close() publishes the complete retained history.
        self.quality_snapshot = self.quality_engine.snapshot(event_limit=8)
        self.last_observation['motion_quality'] = self.quality_snapshot
        self.last_observation['phase_quality'] = self.quality_snapshot.get('phase_quality', {})
        self.last_observation['recoverable_events'] = self.quality_snapshot.get('recoverable_events', [])
        snap = self.scorer.update(self.last_observation)
        elapsed = time.perf_counter()-started
        self.timings['samples'] += 1
        self.timings['total_s'] += elapsed
        self.timings['max_s'] = max(self.timings['max_s'], elapsed)
        self.next_observation = now+1/self.sample_hz
        if snap.get('execution_valid') is False:
            return self.finish('system_error', invalid=True)
        if snap.get('terminated') or snap.get('status') == 'failed':
            return self.finish('terminated')
        if self.auto_finish_on_success and snap.get('ready_to_finish'):
            return self.finish('completed')
        if self.auto_finish_on_success and terminal_review_ready(snap):
            return self.finish('terminal_pending_review')
        if self.max_control_steps is not None and self.completed_control_steps >= self.max_control_steps:
            return self.finish('control_step_limit')
        if self.timeout_s is not None and now-self.started_at >= self.timeout_s-1e-9:
            return self.finish('timeout')
        self.publish(scorer_snapshot=snap)
        return snap

    def fail(self, event, *, invalid=False):
        if self.finished:
            return self.snapshot()
        if not invalid and event['code'] != 'timeout':
            observation = copy_evidence(self.last_observation)
            observation.update(sim_time=float(self.env.data.time), fatal_events=[event])
            self.scorer.update(observation)
        self.termination_event = copy_evidence(event)
        return self.finish(event['code'], invalid=invalid)

    def finish_exception(self, error):
        event, invalid = exception_reason(error)
        return self.fail(event, invalid=invalid)

    def finish(self, reason, *, invalid=False):
        if not self.finished:
            if self.active:
                # Closing between observations must still record the actual
                # deadline/reset time, without fabricating new physical evidence.
                now = float(self.env.data.time)
                last = self.scorer.snapshot().get('sim_time')
                if math.isfinite(now) and (last is None or now >= last):
                    self.scorer.update({'sim_time': now})
                else:
                    invalid = True
                    reason = 'system_error'
            if self.quality_engine is not None:
                self.quality_snapshot = self.quality_engine.close()
                observed_now = float(self.env.data.time)
                previous_time = self.scorer.snapshot().get('sim_time')
                quality_update = {'sim_time': observed_now,
                    'phase_quality': self.quality_snapshot.get('phase_quality', {}),
                    'motion_quality': self.quality_snapshot,
                    'recoverable_events': self.quality_snapshot.get('recoverable_events', [])}
                self.last_observation['recoverable_events'] = quality_update['recoverable_events']
                if not math.isfinite(observed_now) or (previous_time is not None and observed_now < previous_time):
                    quality_update['valid'] = False
                self.scorer.update(quality_update)
            self.scorer.finish(reason, invalid=invalid)
            self.finished = True
            self.active = False
            if self.defer_sealing:
                self.publish(force=True)
            else:
                self.finalize()
        return self.snapshot()

    def finalize(self):
        """Seal a terminal result after the caller has stopped real-time control.

        Normal callers seal synchronously in finish(). Teleop defers disk flush
        and reference replay until SONIC is closed, without rebasing its clock.
        """
        if self.finished and not self.quality_sealed:
            self._seal_quality()
            self.quality_sealed = True
            self.publish(force=True)
        return self.snapshot()

    def mark_execution_frozen(self, reason=None):
        """Called by a controller only after its physics loop has stopped.

        A terminal score alone does not prove the caller stopped stepping.
        Each reset constructs a fresh runtime with this flag cleared.
        """
        if not self.finished:
            raise RuntimeError('Cannot mark an unfinished scoring attempt as frozen')
        if not self.execution_frozen:
            now = float(self.env.data.time)
            self.execution_frozen = True
            self.frozen_reason = reason or self.scorer.snapshot().get('finish_reason')
            self.frozen_sim_time = now if math.isfinite(now) else None
            self.publish(force=True)
        return self.snapshot()

    def invalidate_integrity(self, message):
        """Audited system invalidation; preserve the sealed physics evidence."""
        from g1_factory_scoring_backend import module
        apply_review = module('g1_task_scoring', self.env.scene, self.env.task['id']).apply_review
        self.finish('system_error', invalid=True)
        original = self.scorer.snapshot()
        self.integrity_result = apply_review(original, {
            'valid': False, 'reviewer': 'benchmark_integrity_check', 'note': str(message)})
        self.integrity_result['integrity_check'] = {
            'valid': False, 'message': str(message), 'original_scoring_snapshot': original}
        self.publish(force=True)
        return self.snapshot()

    def snapshot(self, *, scorer_snapshot=None):
        result = (copy_evidence(self.integrity_result) if self.integrity_result is not None
                  else scorer_snapshot if scorer_snapshot is not None else self.scorer.snapshot())
        now = float(self.env.data.time)
        result.update(episode_id=self.episode_id, scene=self.env.scene,
                      simulation_epoch=self.case.get('simulation_epoch', self.episode_id),
                      case_id=self.case.get('case_id'), episode_seed=self.case.get('episode_seed'),
                      appearance=copy_evidence(getattr(self.env,'scene_appearance',{})),
                      control_mode=self.mode, observed_sim_time=now if math.isfinite(now) else None,
                      updated_at=time.time(), task_deadline_s=self.timeout_s,
                      limit_mode='control_steps' if self.max_control_steps is not None else 'sim_seconds',
                      max_control_steps=self.max_control_steps, completed_control_steps=self.completed_control_steps,
                      captured_physics_steps=self.captured_physics_steps,
                      control_substeps=self.control_substeps,
                      measurement_hz=self.sample_hz,
                      metrics=copy_evidence(self.last_observation.get('metrics',{})),
                      unavailable=copy_evidence(self.last_observation.get('unavailable',[])),
                      termination_event=copy_evidence(self.termination_event),
                      scoring_performance=dict(self.timings),
                      quality_performance=dict(self.quality_timings),
                      quality_measurement_hz=100.,
                      motion_quality=copy_evidence(self.quality_snapshot),
                      quality_artifacts=copy_evidence(self.quality_artifacts),
                      quality_trace=self.quality_writer.status() if self.quality_writer else None,
                      quality_reference={'path': str(self.quality_reference_path) if self.quality_reference_path else None,
                                         'mode': self.mode,
                                         'policy': ('teleop_fixed_100' if self.mode == 'teleop' else
                                             'dataset_trajectories' if any(r.get('policy') == 'dataset_trajectories'
                                                 for r in self.quality_reference_bank or []) else
                                             'saved_collected_trajectory')},
                      lifecycle='finished' if self.finished else 'running' if self.active else 'waiting')
        result.update(execution_frozen=self.execution_frozen,
                      frozen_reason=self.frozen_reason, frozen_sim_time=self.frozen_sim_time)
        return self._task_rule_snapshot(result)

    def _task_rule_snapshot(self, result):
        """Use the same task rules in the panel, saved outcome and trace footer."""
        result['scoring_backend'] = 'g1_task_scoring'
        from factory_scoring_20261123 import uses_updated_scoring
        if uses_updated_scoring(self.env.scene, self.env.task['id']):
            result['physical_observer_backend'] = 'factory_scoring_20261123'
            result['task_version'] = 'industrial-parts-remap-20261126-v1'
        # Show the scene's current instruction/bindings while retaining the
        # immutable atlas rubric and its original scoring weights and hash.
        if self.env.task.get('instruction'):
            result['task_name'] = self.env.task['instruction']
        if self.env.task.get('terminal_description'):
            result['terminal_rule'] = self.env.task['terminal_description']
        if self.env.task.get('failure_description'):
            result['failure_rule'] = self.env.task['failure_description']
        descriptions = self.env.task.get('scoring_phase_descriptions', {})
        for phase in result.get('phases', []):
            description = descriptions.get(phase['id'], {})
            for source, destination in (('name', 'name'), ('completion', 'completion_rule'), ('failure', 'failure_rule')):
                if source in description:
                    phase[destination] = description[source]
        if self.env.task.get('scoring_condition_version'):
            result['scoring_condition_version'] = self.env.task['scoring_condition_version']
        result['auto_finish_on_success'] = self.auto_finish_on_success
        result['success_completion_policy'] = ('automatic' if self.auto_finish_on_success
                                               else 'manual')
        observer = getattr(self, 'observer', None)
        result['task_object_bindings'] = list(
            getattr(observer, 'objects', self.env.task.get('objects', [])))
        if self.env.task.get('scoring_candidates'):
            result['task_object_candidates'] = list(self.env.task['scoring_candidates'])
            result['selected_task_object'] = getattr(observer, 'selected_object', None)
        return result

    def publish(self, *, force=False, scorer_snapshot=None):
        # update() already returns a detached scorer snapshot. Reuse it and
        # build dashboard metadata only when a publication is actually due.
        snapshot = self.snapshot() if scorer_snapshot is None else scorer_snapshot
        signature = (snapshot.get('status'), tuple(p.get('complete') for p in snapshot.get('phases', [])),
                     len(snapshot.get('fatal_events',[])), self.finished)
        now = time.monotonic()
        if force or signature != self.last_signature or now >= self.next_publish:
            if scorer_snapshot is not None:
                snapshot = self.snapshot(scorer_snapshot=scorer_snapshot)
            if self.panel:
                self.panel.publish(snapshot)
            self.last_signature = signature
            self.next_publish = now+.2
        return snapshot
