"""A05 online stage gates, continuous quality, pause/retry and terminal latch."""
from collections import deque
from copy import deepcopy
import json
import math
from pathlib import Path
import time

import numpy as np

from g1_a05_quality import QualityAccumulator, stage_points


CONFIG = Path(__file__).resolve().parent / 'configs/a05_benchmark_v1.json'
TERMINAL = {'SUCCEEDED', 'FAILED', 'ABORTED_SYSTEM'}


def load_config(path=CONFIG):
    config = json.loads(Path(path).read_text())
    if config.get('placement_release_order') != 'either':
        raise ValueError('A05 v1.1 requires placement_release_order="either"; update the benchmark config')
    if config.get('placement_position_rule') != 'tabletop_support':
        raise ValueError('A05 v1.2 requires placement_position_rule="tabletop_support"; update the benchmark config')
    if (config['stage_names'] != ['approach', 'grasp_lift', 'carry', 'place', 'release_stable']
            or config['stage_weights'] != [.2]*5):
        raise ValueError('A05 requires five equally weighted stages')
    if config['dimension_weights'] != {'completion': .5, 'operation_quality': .25, 'robot_quality': .25}:
        raise ValueError('A05 requires 50/25/25 scoring')
    for key in ('timeout_sim_s', 'approach_distance_m', 'hold_duration_s', 'stable_duration_s',
                'lift_height_m', 'contact_gap_tolerance_s', 'desk_edge_margin_m',
                'release_clearance_m', 'stable_linear_speed_m_s', 'stable_angular_speed_rad_s',
                'place_quality_followup_s', 'support_weight_fraction', 'surface_tolerance_m'):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f'Invalid benchmark threshold {key}')
    for weights in [config['robot_weights'], *config['operation_weights'].values()]:
        if not math.isclose(sum(weights.values()), 1.) or any(v < 0 for v in weights.values()):
            raise ValueError('Quality weights must sum to one')
    for key, (good, bad) in config['quality_bands'].items():
        if not math.isfinite(good) or not math.isfinite(bad) or not bad > good:
            raise ValueError(f'Invalid quality band {key}')
    return config


class A05Benchmark:
    def __init__(self, config=None, *, attempt_id=None, run_id=None):
        self.config = deepcopy(config or load_config())
        self.attempt_id, self.run_id = attempt_id, run_id
        self.status = 'WAITING'
        self.reason = None
        self.stage_index = 0
        self.elapsed = self.stable_held = self.lift_held = 0.
        self.last_contact_time = None
        self.last_unsupported_time = None
        self.was_over = False
        self.carry_entry = False
        self.acquired_once = False
        self.seen_table_support = False
        self.release_started = False
        self.grasp_attempts = self.regrasp_count = 0
        self.first_grasp_success = False
        self._grasp_try = False
        self._grasp_try_lost = 0.
        self.walk_distance = 0.
        self.events, self.metrics = [], []
        self.metric_columns = None
        self.history = deque()
        self.current = None
        self.pause_started = None
        self.pause_wall_s = 0.
        self.pause_count = 0
        self.stages = [dict(stage=name, passed=False, completion_score=0,
                            weighted_points=0., operation_quality=None, robot_quality=None,
                            quality_valid=False, score_locked=False, passed_at_s=None)
                       for name in self.config['stage_names']]
        self.accumulators = [QualityAccumulator(name, self.config) for name in self.config['stage_names']]

    @property
    def terminal(self):
        return self.status in TERMINAL

    def event(self, kind, **values):
        self.events.append({'event': kind, 'elapsed_s': self.elapsed, **values})

    def start(self, initial):
        if self.status != 'WAITING':
            raise RuntimeError('Benchmark can only start once')
        self.initial = dict(initial)
        self.start_sim = self.last_sim = float(initial['sim_time_s'])
        self.initial_com_z = float(initial['com_z_m'])
        self.previous_base = (initial['base_x_m'], initial['base_y_m'])
        self.started_unix_s = time.time()
        self.status = 'RUNNING'
        self.event('started', initial=initial)

    def pause(self, reason='menu'):
        if self.status == 'RUNNING':
            self.status = 'PAUSED'
            self.pause_count += 1
            self.pause_started = time.monotonic()
            self.event('paused', reason=reason)

    def resume(self):
        if self.status == 'PAUSED':
            self.pause_wall_s += time.monotonic()-self.pause_started
            self.pause_started = None
            self.status = 'RUNNING'
            self.event('resumed')

    def _score(self, index, lock=False):
        stage = self.stages[index]
        if stage['score_locked']:
            return
        stage.update(self.accumulators[index].result())
        stage['weighted_points'] = stage_points(stage['passed'], stage['operation_quality'],
                                                stage['robot_quality'], index, self.config)
        if lock:
            stage['score_locked'] = True

    def _pass(self, index):
        stage = self.stages[index]
        if stage['passed']:
            return
        stage.update(passed=True, completion_score=100, passed_at_s=self.elapsed)
        self._score(index, lock=index != 3)
        self.event('stage_passed', stage=stage['stage'])
        self.stage_index = index+1
        if self.stage_index < 5:
            # Include the approach to table contact/hand release, not just a
            # zero-length completion instant. All later phase samples follow.
            if self.stage_index in (3, 4):
                for sample in self.history:
                    if self.elapsed-sample['_elapsed'] <= .5:
                        self.accumulators[self.stage_index].add(sample, sample['dt'])

    def observe(self, measurement, dt=None):
        if self.status != 'RUNNING':
            return
        m = dict(measurement)
        now = float(m['sim_time_s'])
        if now <= self.last_sim:
            return
        dt = now-self.last_sim
        self.last_sim = now
        self.elapsed = now-self.start_sim
        m['dt'] = dt
        m['lift_m'] = m['com_z_m']-self.initial_com_z
        self.current = m
        # Fatal outcomes win over milestone/success in the same substep.
        if not m.get('finite', True):
            self._record(m)
            self.finish('ABORTED_SYSTEM', 'nonfinite_state'); return
        if m.get('fallen'):
            self._record(m)
            self.finish('FAILED', 'robot_fall'); return
        if m.get('floor_contact'):
            self._record(m)
            self.finish('FAILED', 'object_on_floor'); return
        if self.elapsed >= self.config['timeout_sim_s']-1e-9:
            self._record(m)
            self.finish('FAILED', 'timeout'); return
        base = (m['base_x_m'], m['base_y_m'])
        self.walk_distance += math.hypot(base[0]-self.previous_base[0], base[1]-self.previous_base[1])
        self.previous_base = base
        if m['hand_contact']:
            self.last_contact_time = self.elapsed
        gap = math.inf if self.last_contact_time is None else self.elapsed-self.last_contact_time
        grace = gap <= self.config['contact_gap_tolerance_s']+1e-9
        # A gap is bridged only if the object remains unsupported and moves
        # continuously; a fast falling/tossed object cannot gain hold time.
        continuous = grace and (m['hand_contact'] or
                     (m['linear_speed_m_s'] < 1.0 and m.get('lift_m', 0.) >= self.config['lift_height_m']))
        holding = bool(continuous and not m['furniture_supported'])
        m['holding_window'] = bool(holding and self.last_contact_time is not None)
        m['contact_gap_s'] = gap if math.isfinite(gap) else -1.
        if self.acquired_once and holding and m['over_desk'] and not self.was_over:
            self.carry_entry = True
        self.was_over = bool(m['over_desk'])
        if not holding and not m['desk_supported']:
            self.carry_entry = False
        # After carrying, tabletop support may precede or follow hand release.
        # The target tabletop's real support is sufficient for position;
        # shape overhang and edge clearance remain diagnostics only.
        if self.stage_index >= 2 and m['desk_supported']:
            if not self.seen_table_support:
                self.event('table_support', hand_contact=bool(m['hand_contact']))
            self.seen_table_support = True
        m['recontact'] = bool(self.release_started and m['robot_contact'])
        if self.stage_index >= 4 and not m['robot_contact']:
            self.release_started = True
        if m['hand_contact'] and not self._grasp_try and m['lift_m'] >= .02:
            self.grasp_attempts += 1
            self.regrasp_count = max(0, self.grasp_attempts-1)
            self._grasp_try = True
            self.event('grasp_attempt', number=self.grasp_attempts)
        if self._grasp_try:
            self._grasp_try_lost = self._grasp_try_lost+dt if not m['hand_contact'] else 0.
            if self._grasp_try_lost > self.config['contact_gap_tolerance_s'] and (m['bed_supported'] or m['furniture_supported']):
                self._grasp_try = False
                self._grasp_try_lost = 0.
                self.event('grasp_retry_available')
        m['_elapsed'] = self.elapsed
        self.current = m
        if self.stage_index < 5:
            self.accumulators[self.stage_index].add(m, dt)
        if self.stages[3]['passed'] and not self.stages[3]['score_locked']:
            self.accumulators[3].add(m, dt)
            if self.elapsed-self.stages[3]['passed_at_s'] >= self.config['place_quality_followup_s']:
                self._score(3, lock=True)
                self.event('quality_locked', stage='place')
        # At most one ordered gate per physical sample.
        i = self.stage_index
        if i == 0 and m['hand_distance_m'] <= self.config['approach_distance_m'] and m['bed_supported']:
            self._pass(0)
        elif i == 1:
            if holding and m['lift_m'] >= self.config['lift_height_m']:
                self.lift_held += dt
            else:
                self.lift_held = 0.
            if self.lift_held >= self.config['hold_duration_s']-1e-9:
                self.acquired_once = True
                self.first_grasp_success = self.grasp_attempts == 1
                self._pass(1)
        elif i == 2 and self.carry_entry and holding and m['over_desk']:
            self._pass(2)
        elif i == 3 and m['desk_supported']:
            self._pass(3)
        elif i == 4:
            stable = (m['desk_supported']
                      and not m['robot_contact'] and m['hand_distance_m'] >= self.config['release_clearance_m']
                      and m['linear_speed_m_s'] <= self.config['stable_linear_speed_m_s']
                      and m['angular_speed_rad_s'] <= self.config['stable_angular_speed_rad_s'])
            self.stable_held = self.stable_held+dt if stable else 0.
            if self.stable_held >= self.config['stable_duration_s']-1e-9:
                self._pass(4)
                self._score(3, lock=True)
                self.finish('SUCCEEDED', 'completed')
        self.history.append(m)
        while self.history and self.elapsed-self.history[0]['_elapsed'] > .5:
            self.history.popleft()
        # Scalar measurements only: no qpos/qvel/control trajectory export.
        self._record(m)

    def _record(self, m):
        if self.metric_columns is None:
            self.metric_columns = sorted(key for key, value in m.items()
                                         if value is None or isinstance(value, (int, float, bool)))
        self.metrics.append(tuple(float('nan') if m.get(key) is None else float(m[key])
                                  for key in self.metric_columns))

    def finish(self, status, reason):
        if self.terminal or self.status == 'WAITING':
            return False
        if status not in TERMINAL:
            raise ValueError(status)
        if self.pause_started is not None:
            self.pause_wall_s += time.monotonic()-self.pause_started
            self.pause_started = None
        for index in range(5):
            if not self.stages[index]['score_locked']:
                self._score(index, lock=True)
        self.status, self.reason = status, reason
        self.ended_unix_s = time.time()
        self.event('finished', status=status, reason=reason)
        return True

    def snapshot(self, *, include_metric_details=True):
        # Live transport/UI needs only scores. Avoid copying every completed
        # phase's raw measurement history just to remove it again at 50 Hz.
        stages = (deepcopy(self.stages) if include_metric_details else
                  [{k:v for k,v in stage.items() if k != 'metric_details'} for stage in self.stages])
        for index, stage in enumerate(stages):
            if not stage['score_locked']:
                stage.update(self.accumulators[index].result(include_details=include_metric_details))
                stage['weighted_points'] = stage_points(stage['passed'], stage['operation_quality'],
                    stage['robot_quality'], index, self.config)
        score_valid = all(not s['passed'] or s['quality_valid'] for s in stages)
        total = sum(s['weighted_points'] or 0. for s in stages)
        return dict(schema='g1-a05-benchmark-v1', version=self.config['version'],
            placement_release_order=self.config['placement_release_order'],
            placement_position_rule=self.config['placement_position_rule'],
            quality_calibration=self.config['quality_calibration'],
            run_id=self.run_id, attempt_id=self.attempt_id, status=self.status, reason=self.reason,
            started=self.status != 'WAITING', task_success=self.status == 'SUCCEEDED',
            elapsed_sim_s=self.elapsed, timeout_sim_s=self.config['timeout_sim_s'],
            score=total if score_valid else None, score_valid=score_valid,
            stage_index=self.stage_index, stages=stages, hold_s=self.lift_held, stable_s=self.stable_held,
            grasp_attempts=self.grasp_attempts, regrasp_count=self.regrasp_count,
            first_grasp_success=self.first_grasp_success, walk_distance_m=self.walk_distance,
            pause_count=self.pause_count, pause_wall_s=self.pause_wall_s,
            started_unix_s=getattr(self, 'started_unix_s', None),
            ended_unix_s=getattr(self, 'ended_unix_s', None),
            result_path=getattr(self, 'result_path', None),
            hint=self.hint())

    def hint(self):
        if self.terminal:
            return f'{self.reason} | R: retry, Esc: exit'
        if self.status == 'WAITING':
            return 'Waiting for SONIC start'
        if self.status == 'PAUSED':
            return 'Menu paused; same attempt'
        return ('Approach toy on bed', 'Lift 8 cm and hold for 1 s',
                'Carry held toy from outside to above desk', 'Place toy on target tabletop',
                'Release 2 cm; keep stable for 2 s')[min(self.stage_index, 4)]

    def public_status(self):
        return self.snapshot(include_metric_details=False)


class A05Observer:
    def __init__(self, measurements, benchmark):
        self.measurements, self.benchmark = measurements, benchmark
        self.timings = {'count': 0, 'total_s': 0., 'max_s': 0.}
        self._pre_cost = 0.

    def before_step(self):
        if self.benchmark.status == 'RUNNING':
            if not (np.isfinite(self.measurements.data.qpos).all() and
                    np.isfinite(self.measurements.data.qvel).all()):
                self.benchmark.finish('ABORTED_SYSTEM', 'nonfinite_state')
                return
            started = time.perf_counter()
            self.measurements.begin_substep()
            self._pre_cost = time.perf_counter()-started

    def after_step(self):
        if self.benchmark.status == 'RUNNING':
            started = time.perf_counter()
            measurement = self.measurements.end_substep()
            if measurement is not None:
                self.benchmark.observe(measurement)
                elapsed = self._pre_cost + time.perf_counter()-started
                self.timings['count'] += 1
                self.timings['total_s'] += elapsed
                self.timings['max_s'] = max(self.timings['max_s'], elapsed)
