"""Pure, candidate motion-quality algorithms; no simulator/control imports.

Smoothness uses movement-time averages; contact events have bounded budgets.
A missing signal is never a 100 or a not-applicable declaration. F/B aggregation
and weights remain the scorer's responsibility. SPARC follows the author's
frequency-normalized spectral arc length, on discrete task-point speed segments.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

import numpy as np

CONFIG_PATH = Path(__file__).resolve().parent / 'configs/g1_motion_quality_20261201_unified_equal_weights.json'
ENGINE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
QUALITY_KEYS = ('smoothness', 'continuity', 'pathEconomy', 'timeEfficiency',
                'balance', 'objectRelation', 'contact')
GROUPS = {'fluency': QUALITY_KEYS[:4], 'stability': QUALITY_KEYS[4:]}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _file_hash(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def load_config(path=None):
    """Return a detached JSON config; hash excludes the computed hash field."""
    value = json.loads(Path(path or CONFIG_PATH).read_text())
    value.pop('config_sha256', None)
    if value.get('sample_hz', 0) <= 0:
        raise ValueError('sample_hz must be positive')
    value['config_sha256'] = _digest(value)
    return value


def _config(config):
    result = deepcopy(config) if config is not None else load_config()
    result.pop('config_sha256', None)
    result['config_sha256'] = _digest(result)
    return result


def _vector(value, size=3):
    try:
        result = np.asarray(value, dtype=float)
        if result.shape == (size,) and np.isfinite(result).all():
            return result
    except (TypeError, ValueError):
        pass
    return None


def _rotation(value):
    try:
        result = np.asarray(value, dtype=float)
        if result.shape == (3, 3) and np.isfinite(result).all():
            return result
    except (TypeError, ValueError):
        pass
    return None


def _number(value):
    return isinstance(value, (int, float, np.number)) and math.isfinite(float(value))


def _norm(value):
    v = _vector(value)
    return None if v is None else float(np.linalg.norm(v))


def _bounded_bad(value, good, bad):
    if bad == good:
        return float(value > good)
    return float(np.clip((value-good)/(bad-good), 0., 1.))


def _angle(a, b):
    a, b = _rotation(a), _rotation(b)
    if a is None or b is None:
        return None
    return math.acos(float(np.clip((np.trace(a.T @ b)-1.)/2., -1., 1.)))


def sparc(movement_speed, fs, padlevel=4, fc=10., amp_th=.05):
    """SPARC of a finite, uniformly sampled, nonnegative speed signal.

    Author's ISC implementation: github.com/siva82kb/SPARC. Returns None for
    static/invalid data, rather than treating no movement as perfect smoothness.
    ``-sqrt(2)`` is close to the Gaussian example; less negative is smoother.
    """
    speed = np.asarray(movement_speed, dtype=float)
    if speed.ndim != 1 or len(speed) < 3 or not np.isfinite(speed).all():
        return None
    if fs <= 0 or np.any(speed < 0) or float(speed.sum()) <= 1e-12:
        return None
    nfft = 2 ** (int(np.ceil(np.log2(len(speed)))) + int(padlevel))
    spectrum = np.abs(np.fft.rfft(speed, n=nfft))
    spectrum /= spectrum.max()
    frequency = np.fft.rfftfreq(nfft, 1./fs)
    indices = np.flatnonzero((frequency <= fc) & (spectrum >= amp_th))
    if len(indices) < 2:
        return None
    lo, hi = int(indices[0]), int(indices[-1])
    x, y = frequency[lo:hi+1], spectrum[lo:hi+1]
    width = x[-1]-x[0]
    if width <= 0:
        return None
    return float(-np.sum(np.sqrt((np.diff(x)/width)**2 + np.diff(y)**2)))


def jerk_diagnostic(positions, times):
    """RMS translational jerk (m/s³); diagnostic only, never silently scores."""
    p, t = np.asarray(positions, float), np.asarray(times, float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 7 or len(p) != len(t):
        return None
    if not np.isfinite(p).all() or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        return None
    v = np.gradient(p, t, axis=0, edge_order=2)
    a = np.gradient(v, t, axis=0, edge_order=2)
    j = np.gradient(a, t, axis=0, edge_order=2)
    return float(np.sqrt(np.mean(np.sum(j[3:-3]**2, axis=1))))


def support_margin(point_xy, support_polygon_xy):
    """Signed distance to a convex support hull. None for <3 noncollinear points."""
    try:
        p = np.asarray(point_xy, float)
        points = sorted(set(tuple(map(float, v)) for v in support_polygon_xy))
        if p.shape != (2,) or len(points) < 3 or not np.isfinite(points).all():
            return None
    except (TypeError, ValueError):
        return None
    def cross(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    lower, upper = [], []
    for q in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    for q in reversed(points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3:
        return None
    distances = []
    for i, a in enumerate(hull):
        a, b = np.asarray(a), np.asarray(hull[(i+1) % len(hull)])
        delta = b-a
        distances.append(float((delta[0]*(p-a)[1]-delta[1]*(p-a)[0]) / np.linalg.norm(delta)))
    return min(distances)


def initial_state_from_sample(sample):
    """Portable initial-state record; prefer the sampler's fully bound state."""
    if isinstance(sample.get('initial_state'), dict):
        return deepcopy(sample['initial_state'])
    robot = sample.get('robot', {})
    objects = sample.get('objects', {})
    state = dict(task_id=sample.get('task_id'), epoch=sample.get('epoch'),
                 robot=dict(position=robot.get('pelvis_position'),
                            rotation=robot.get('pelvis_rotation'),
                            joint_positions=robot.get('joint_positions')),
                 objects={k: dict(position=v.get('position'), rotation=v.get('rotation'),
                                  soft_body=bool(v.get('soft_body')))
                          for k, v in objects.items()},
                 goals=deepcopy(sample.get('goals', {})),
                 binding_sha256=sample.get('binding_sha256'),
                 model_signature=sample.get('model_signature'))
    return state


def _pose(record):
    if not isinstance(record, dict):
        return None, None
    position = record.get('position', record.get('pelvis_position'))
    rotation = record.get('rotation', record.get('pelvis_rotation'))
    return _vector(position), _rotation(rotation)


def compare_initial_states(current, recorded, config=None):
    """Strict identity-frame matching; no obstacle-agnostic path transforms.

    Exact matching initial hashes suffice. Otherwise compare all bound objects,
    robot pose/joints and goals. Unknown pose orientation is a mismatch, except
    a declared soft-body orientation (centroid translation still required).
    """
    c = (config or load_config())['reference']
    info = dict(matched=False, rule='identity_only', reasons=[], distances={})
    if not current or not recorded:
        info['reasons'].append('initial_state_missing')
        return info
    # Epoch/time are provenance, not pose equality.
    def canonical(state):
        return {k: v for k, v in state.items() if k not in ('epoch', 'sim_time', 'sha256')}
    exact = _digest(canonical(current)) == _digest(canonical(recorded))
    for key in ('task_id', 'scene', 'binding_sha256', 'model_signature'):
        if key != 'task_id' and (current.get(key) is None or recorded.get(key) is None):
            info['reasons'].append(key + '_missing')
        if current.get(key) != recorded.get(key):
            info['reasons'].append(key + '_mismatch')
    def check_pose(key, a, b, ptol, rtol, soft=False):
        pa, ra = _pose(a)
        pb, rb = _pose(b)
        if pa is None or pb is None:
            info['reasons'].append(key + '_position_missing')
            return
        d = float(np.linalg.norm(pa-pb))
        angle = _angle(ra, rb)
        info['distances'][key] = dict(position_m=d, rotation_rad=angle)
        if d > ptol:
            info['reasons'].append(key + '_position_mismatch')
        if angle is None and not soft:
            info['reasons'].append(key + '_rotation_missing')
        elif angle is not None and angle > rtol:
            info['reasons'].append(key + '_rotation_mismatch')
    for key in ('task_spec_sha256', 'goal_signature', 'goal_regions'):
        if key in current or key in recorded:
            if current.get(key) != recorded.get(key):
                info['reasons'].append(key + '_mismatch')
    robot_a, robot_b = current.get('robot', {}), recorded.get('robot', {})
    check_pose('robot', robot_a, robot_b, c['robot_position_tolerance_m'], c['robot_yaw_tolerance_rad'])
    ja, jb = robot_a.get('joint_positions'), robot_b.get('joint_positions')
    if ja is not None or jb is not None:
        try:
            qa, qb = np.asarray(ja, float), np.asarray(jb, float)
            rms = float(np.sqrt(np.mean((qa-qb)**2))) if qa.shape == qb.shape and qa.size else None
            if rms is None or not math.isfinite(rms) or rms > c['joint_rms_tolerance_rad']:
                info['reasons'].append('joint_initial_mismatch')
        except (ValueError, TypeError):
            info['reasons'].append('joint_initial_missing')
    for group, ptol, rtol in [('objects', c['object_position_tolerance_m'], c['object_rotation_tolerance_rad']),
                              ('goals', c['goal_position_tolerance_m'], c['goal_rotation_tolerance_rad'])]:
        a, b = current.get(group, {}), recorded.get(group, {})
        if set(a) != set(b):
            info['reasons'].append(group + '_binding_mismatch')
            continue
        for name in a:
            pose_ptol, pose_rtol = ptol, rtol
            if group == 'goals' and (a[name].get('movable') or b[name].get('movable')):
                if bool(a[name].get('movable')) != bool(b[name].get('movable')):
                    info['reasons'].append('goal_mobility_binding_mismatch:' + name)
                if a[name].get('frame') != b[name].get('frame'):
                    info['reasons'].append('goal_frame_binding_mismatch:' + name)
                pose_ptol, pose_rtol = c['object_position_tolerance_m'], c['object_rotation_tolerance_rad']
            check_pose(group + ':' + name, a[name], b[name], pose_ptol, pose_rtol,
                       bool(a[name].get('soft_body')) and group == 'objects')
    info['matched'] = not info['reasons']
    if exact and info['matched']:
        info['rule'] = 'exact_initial_state_identity'
    info['distance'] = sum(v['position_m'] for v in info['distances'].values())
    return info


def _phase_list(context):
    phases = context.get('phases', []) if isinstance(context, dict) else context
    if isinstance(phases, dict):
        return [dict(v, phase_id=k) for k, v in phases.items()]
    return [dict(p) for p in (phases or []) if isinstance(p, dict) and p.get('phase_id')]


class _Phase:
    def __init__(self, pid):
        self.id = pid
        self.context = {}
        self.costs = {k: 0. for k in QUALITY_KEYS}
        self.measured = set()
        self.missing = {k: set() for k in QUALITY_KEYS}
        self.events = {k: [] for k in QUALITY_KEYS}
        self.event_lookup = {k: {} for k in QUALITY_KEYS}
        self.evidence = {k: {} for k in QUALITY_KEYS}
        self.start = self.end = None
        self.complete = False
        self.attempt = None
        self.last = None
        self.path = 0.
        self.duration = 0.
        self.pause_s = 0.
        self.has_moved = False
        self.buffer = []
        self.motion_buffers = {}
        self.motion_last = {}
        self.motion_stationary = {}
        self.path_channels = {}
        self.smooth_channel_cost = {}
        self.smooth_channel_seconds = {}
        self.smooth_channel_integral = {}
        self.provisional_time = -math.inf
        self.provisional_result = None
        self.segment_stationary = 0.
        self.segment_count = 0
        self.relation_anchors = {}
        self.relation_required = set()
        self.relation_observed = set()
        self.relation_missing_s = {}
        self.contact_force = {}
        self.contact_peak_cost = {}
        self.contact_onsets = {}
        self.contact_budgets = dict(loss=0., instability=0., impact=0.)
        self.contact_eligible_s = self.contact_abnormal_s = 0.
        self.unsupported_s = 0.
        self.reference = None
        self.reference_match = None


class MotionQualityAccumulator:
    """Append-only per-phase evidence. add_sample is intended at 100 Hz.

    set_phase_context is independent of sample integration, so a completion at
    the last sample's timestamp is not lost and never adds artificial duration.
    snapshot computes provisional SPARC at a bounded cadence; close finalizes it.
    """
    def __init__(self, task_id, mode='teleop', config=None, reference=None, initial_state=None):
        if mode not in ('teleop', 'autonomous'):
            raise ValueError("mode must be 'teleop' or 'autonomous'")
        self.task_id, self.mode = task_id, mode
        self.config = _config(config)
        if task_id not in self.config.get('task_phase_profiles', {}):
            raise ValueError(f'No fixed quality applicability mapping for {task_id}')
        self.initial_state = deepcopy(initial_state)
        self.references = [] if reference is None else (reference if isinstance(reference, list) else [reference])
        self.phases = {}
        self.last_time = None
        self.first_time = None
        self.sample_count = 0
        self.gap_count = 0
        self.duplicates = 0
        self.closed = False
        self.unavailable = []
        self._cached = None
        self._cache_time = -math.inf
        self._new_context = True
        self._reference_diagnostics = []
        self._reference_match_cache = {}
        self._hand_contacts = {}
        self._impact_contacts = {}
        self._contact_frame = {}
        self._quality_excluded = False
        from g1_recoverable_deviations import (RecoverableDeviationTracker,
            RegraspOnlyTracker, REGRASP_POLICY_VERSION)
        event_config = self.config.get('recoverable_events', {})
        policy = event_config.get('policy_version', 'recoverable-occurrences-v1')
        if policy not in ('recoverable-occurrences-v1', REGRASP_POLICY_VERSION):
            raise ValueError('Unknown recoverable event policy: '+str(policy))
        tracker = RegraspOnlyTracker if policy == REGRASP_POLICY_VERSION else RecoverableDeviationTracker
        self.recoverable = tracker(task_id, event_config)

    def _phase(self, pid):
        if pid not in self.config['task_phase_profiles'][self.task_id]:
            raise ValueError(f'Unknown phase: {pid}')
        if pid not in self.phases:
            p = self.phases[pid] = _Phase(pid)
            p.context.update(self.config['task_phase_profiles'][self.task_id][pid])
            self._select_reference(p)
        return self.phases[pid]

    def _select_reference(self, phase):
        if self.mode == 'teleop':
            return
        candidates = []
        for ref in self.references:
            if ref.get('task_id') != self.task_id or not ref.get('eligible'):
                continue
            if ref.get('engine_sha256') != ENGINE_SHA256:
                self._reference_diagnostics.append(dict(phase_id=phase.id, reference_sha256=ref.get('reference_sha256'), matched=False, reasons=['measurement_implementation_mismatch; rebuild from sealed trace']))
                continue
            if ref.get('config_sha256') != self.config['config_sha256']:
                self._reference_diagnostics.append(dict(phase_id=phase.id, reference_sha256=ref.get('reference_sha256'), matched=False, reasons=['measurement_config_mismatch; rebuild reference from original sealed trace with current config']))
                continue
            phase_ref = ref.get('phases', {}).get(phase.id)
            if not phase_ref:
                continue
            if ref.get('policy') == 'dataset_trajectories':
                # A user-selected demonstration pool is an empirical task
                # baseline, with no identity-pose filter. Its full scoring
                # traces and median aggregation are frozen before evaluation.
                phase.reference = deepcopy(phase_ref)
                phase.reference_match = dict(
                    policy='dataset_trajectories', reference_sha256=ref.get('reference_sha256'),
                    source_dataset=ref.get('source_dataset'), phase_id=phase.id,
                    aggregation=ref.get('aggregation'), scope=ref.get('scope'),
                    reference_count=phase_ref.get('reference_count'),
                    episode_indices=deepcopy(phase_ref.get('episode_indices', [])),
                    initial_state_matching='task_distribution_no_pose_filter')
                return
            reference_key = ref.get('reference_sha256', str(id(ref)))
            if reference_key not in self._reference_match_cache:
                self._reference_match_cache[reference_key] = compare_initial_states(self.initial_state, ref.get('initial_state'), self.config)
            match = self._reference_match_cache[reference_key]
            self._reference_diagnostics.append(dict(phase_id=phase.id, reference_sha256=ref.get('reference_sha256'), **match))
            if match['matched']:
                candidates.append((match.get('distance', 0.), ref, phase_ref, match))
        if candidates:
            _, ref, values, match = min(candidates, key=lambda item: (item[0], item[1].get('reference_sha256', '')))
            phase.reference = deepcopy(values)
            phase.reference_match = dict(reference_sha256=ref.get('reference_sha256'),
                                         episode_index=ref.get('episode_index'),
                                         source_dataset=ref.get('source_dataset'), **match)

    def set_phase_context(self, context, sim_time=None, *, copy_context=True):
        """Borrow nested values only when the caller owns an immutable snapshot."""
        if self.closed:
            return
        now = sim_time if sim_time is not None else context.get('sim_time', self.last_time)
        if not _number(now):
            return
        for descriptor in _phase_list(context):
            p = self._phase(descriptor['phase_id'])
            old_attempt = p.context.get('attempt')
            boundary_keys = ('active', 'monitor', 'attempt', 'complete', 'legal_hold')
            changed = any(k in descriptor and descriptor[k] != p.context.get(k) for k in boundary_keys)
            p.context.update(deepcopy(descriptor) if copy_context else descriptor)
            p.complete = p.complete or bool(descriptor.get('complete'))
            if p.complete and p.end is None:
                p.end = float(now)
                self._finish_segment(p)
            if old_attempt is not None and p.context.get('attempt') != old_attempt:
                self._finish_segment(p)
                p.last = None
                p.motion_last.clear()
                p.pause_s = 0.
                p.relation_anchors.clear()
            p.attempt = p.context.get('attempt', 0)
            self._new_context = self._new_context or changed

    def _event(self, p, key, code, value, threshold, amount, now, **details):
        self.recoverable.measurement(code, object_id=details.get('object_id', p.context.get('object_id')),
            phase_id=p.id, value=float(value), threshold=float(threshold),
            details={k: v for k, v in details.items() if k != 'object_id'}, abnormal=amount > 0)
        if amount <= 0:
            return
        event = dict(sim_time=float(now), start_sim_time=float(now), end_sim_time=float(now),
                     object_id=details.pop('object_id', p.context.get('object_id')), value=float(value),
                     min_value=float(value), max_value=float(value), sample_count=1,
                     threshold=float(threshold), phase_id=p.id,
                     attempt_id=p.context.get('attempt', 0), code=code, amount=float(amount), **details)
        signature = (code, event['object_id'], event['attempt_id'], details.get('frame'),
                     details.get('side'), details.get('contact_group'), details.get('channel'))
        previous = p.event_lookup[key].get(signature)
        # Consecutive bad samples become one auditable interval, not thousands
        # of JSON rows. Disjoint events and their exact total cost are retained.
        if previous is not None and now-previous['end_sim_time'] <= self.config['max_sample_gap_s']+1e-9 and code != 'spectral_arc_length':
            previous.update(details)
            previous.update(end_sim_time=float(now), sim_time=float(now), value=float(value),
                            min_value=min(previous['min_value'], float(value)),
                            max_value=max(previous['max_value'], float(value)),
                            sample_count=previous['sample_count']+1,
                            amount=previous['amount']+float(amount))
        else:
            p.events[key].append(event)
            p.event_lookup[key][signature] = event
        p.costs[key] += float(amount)

    @staticmethod
    def _point(sample, p):
        point = p.context.get('task_point')
        if isinstance(point, dict):
            point = point.get('position')
        value = _vector(point)
        if value is not None:
            return value
        # Explicit sampler object identity is a safe fallback for transport,
        # but not reaching/acquisition where the hand is the moving task point.
        if p.context.get('kind') in ('above', 'near', 'hold', 'place', 'upright', 'upright_release', 'push_enter', 'park'):
            obj = sample.get('objects', {}).get(p.context.get('object_id'), {})
            return _vector(obj.get('position'))
        if p.context.get('kind') in ('cross', 'cross_stable'):
            return _vector(sample.get('robot', {}).get('pelvis_position'))
        return None

    def add_sample(self, sample, *, copy_context=True):
        """Accumulate evidence; copy_context=False requires immutable input."""
        if self.closed:
            raise RuntimeError('Cannot add samples to a closed quality accumulator')
        now = sample.get('sim_time')
        if not _number(now):
            raise ValueError('Quality sample requires a finite sim_time')
        now = float(now)
        if self.first_time is None:
            self.first_time = now
        if sample.get('task_id', self.task_id) != self.task_id:
            raise ValueError('Sample task mismatch')
        if self.initial_state is None:
            self.initial_state = initial_state_from_sample(sample)
        self.set_phase_context(sample, now, copy_context=copy_context)
        if self.last_time is not None and now <= self.last_time:
            if now == self.last_time:
                self.duplicates += 1
                return
            raise ValueError('Quality sample sim_time went backwards; create a new epoch accumulator')
        dt = 0. if self.last_time is None else now-self.last_time
        gap = dt > self.config['max_sample_gap_s']
        if gap:
            self.gap_count += 1
        excluded = bool(sample.get('quality_exclusion', {}).get('active')) and self.mode == 'teleop'
        if excluded or gap:
            self._hand_contacts.clear()
            self._impact_contacts.clear()
        self._contact_frame = self._prepare_contacts(sample, now, 0. if gap or excluded else dt)
        previously_excluded = self._quality_excluded
        self._quality_excluded = excluded
        self.recoverable.begin_sample(now, dt, valid=not gap and not excluded
            and not sample.get('recoverable_exclusion', {}).get('active'))
        for descriptor in _phase_list(sample):
            p = self._phase(descriptor['phase_id'])
            active = bool(p.context.get('active', False)) and not p.complete
            monitor = bool(p.context.get('monitor', False))
            if not active and not monitor:
                self._finish_segment(p)
                p.last = None
                p.motion_last.clear()
                continue
            if active and p.start is None:
                p.start = now
            if gap:
                for k in QUALITY_KEYS:
                    p.missing[k].add('sample_gap')
                self._finish_segment(p)
                p.last = None
                p.motion_last.clear()
            interval = 0. if gap else dt
            if excluded:
                if not previously_excluded:
                    self._finish_segment(p)
                p.motion_buffers.clear()
                p.motion_last.clear()
                p.motion_stationary.clear()
                p.provisional_result = None
                p.provisional_time = -math.inf
                p.evidence['smoothness']['startup_exclusion'] = deepcopy(sample['quality_exclusion'])
                p.evidence['contact']['startup_exclusion'] = deepcopy(sample['quality_exclusion'])
            else:
                self._motion(sample, p, now, interval, active)
            self._balance(sample, p, now, interval)
            self._object_relation(sample, p, now, interval)
            if not excluded:
                self._contact(sample, p, now, interval)
            if active and not excluded:
                self.recoverable.route(p.context, self._point(sample, p))
        if hasattr(self.recoverable, 'observe_sample'):
            self.recoverable.observe_sample(sample)
        self.recoverable.end_sample()
        self.last_time = now
        self.sample_count += 1
        self.unavailable = deepcopy(sample.get('unavailable', self.unavailable))

    def _motion(self, sample, p, now, dt, active):
        if not active:
            return
        raw_points = p.context.get('task_points')
        points = {}
        if isinstance(raw_points, dict):
            for name, value in raw_points.items():
                point = _vector(value.get('position') if isinstance(value, dict) else value)
                if point is not None:
                    points[str(name)] = point
        if not points:
            point = self._point(sample, p)
            if point is not None:
                points['task'] = point
        legal_hold = bool(p.context.get('legal_hold')) or p.context.get('motion_expected') is False
        if legal_hold and not points:
            self.recoverable.healthy('pause', p.context.get('object_id'), source='unintended_pause')
            self._finish_segment(p)
            p.pause_s = 0.
            if p.context.get('available') is not False:
                p.measured.add('continuity')
                p.evidence['continuity']['legal_hold_excluded'] = True
            return
        if not points:
            for k in ('smoothness', 'continuity', 'pathEconomy'):
                p.missing[k].add('task_point_unavailable')
            return
        legal_hold = bool(p.context.get('legal_hold')) or p.context.get('motion_expected') is False
        if legal_hold:
            self.recoverable.healthy('pause', p.context.get('object_id'), source='unintended_pause')
            self._finish_segment(p)
            p.pause_s = 0.
            p.measured.add('continuity')
            p.evidence['continuity']['legal_hold_excluded'] = True
            p.motion_last = {name: (now, value.copy()) for name, value in points.items()}
            return
        for name in set(p.motion_last)-set(points):
            self._finish_segment(p, channel=name)
            p.motion_last.pop(name, None)
            p.motion_stationary.pop(name, None)
        speeds, elapsed = [], 0.
        for name, point in points.items():
            previous = p.motion_last.get(name)
            p.motion_last[name] = (now, point.copy())
            if previous is None or dt <= 0:
                p.motion_buffers[name] = [(now, point.copy())]
                continue
            step = now-previous[0]
            if step <= 0:
                continue
            elapsed = max(elapsed, step)
            distance = float(np.linalg.norm(point-previous[1]))
            speed = distance/step
            speeds.append(speed)
            p.path_channels[name] = p.path_channels.get(name, 0.)+distance
            p.motion_buffers.setdefault(name, []).append((now, point.copy()))
            sm = self.config['smoothness']
            p.motion_stationary[name] = p.motion_stationary.get(name, 0.)+step if speed < sm['movement_speed_mps'] else 0.
            if p.motion_stationary[name] >= sm['stationary_split_s']:
                self._finish_segment(p, channel=name)
                p.motion_buffers[name] = [(now, point.copy())]
                p.motion_stationary[name] = 0.
            if len(p.motion_buffers.get(name, [])) > sm['maximum_segment_samples']:
                p.missing['smoothness'].add('unsegmented_motion_exceeds_buffer_limit')
                p.motion_buffers[name] = []
        p.path = max(p.path_channels.values(), default=0.)
        p.duration += elapsed
        if elapsed <= 0:
            return
        progress = p.context.get('effective_progress')
        progress_available = isinstance(progress, (bool, int, float))
        moving = bool(progress) or max(speeds, default=0.) > self.config['continuity']['speed_mps']
        self.recoverable.healthy('pause', p.context.get('object_id'), source='unintended_pause')
        if moving:
            p.has_moved = True
            p.pause_s = 0.
        elif p.has_moved:
            old = max(0., p.pause_s-self.config['continuity']['pause_grace_s'])
            p.pause_s += elapsed
            new = max(0., p.pause_s-self.config['continuity']['pause_grace_s'])
            self._event(p, 'continuity', 'unintended_pause', p.pause_s,
                        self.config['continuity']['pause_grace_s'],
                        (new-old)*self.config['continuity']['penalty_points_per_s'], now)
        if p.has_moved:
            p.measured.add('continuity')
        p.evidence['continuity'].update(path_m=p.path, active_duration_s=p.duration,
                                        legal_hold_excluded=True, effective_progress_available=progress_available,
                                        nontranslational_progress_included=progress_available)
        p.evidence['smoothness']['channel_aggregation'] = 'worst independent channel, never average left/right'
        p.evidence['smoothness']['path_by_channel_m'] = dict(p.path_channels)

    def _segment(self, buffer):
        sm = self.config['smoothness']
        if len(buffer) < sm['minimum_samples']:
            return None
        t = np.array([a[0] for a in buffer])
        xyz = np.array([a[1] for a in buffer])
        speeds = np.linalg.norm(np.diff(xyz, axis=0), axis=1)/np.diff(t)
        moving = np.flatnonzero(speeds > sm['movement_speed_mps'])
        if not len(moving):
            return None
        start, end = max(0, moving[0]-1), min(len(t)-1, moving[-1]+2)
        t, xyz = t[start:end+1], xyz[start:end+1]
        duration = float(t[-1]-t[0])
        path = float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum())
        if len(t) < sm['minimum_samples'] or duration < sm['minimum_duration_s'] or path < sm['minimum_path_m']:
            return None
        if np.max(np.diff(t)) > self.config['max_sample_gap_s']:
            return None
        # Bounded interpolation onto the declared uniform grid; never across a gap.
        grid = np.arange(t[0], t[-1]+.25/self.config['sample_hz'], 1./self.config['sample_hz'])
        points = np.column_stack([np.interp(grid, t, xyz[:, i]) for i in range(3)])
        speed = np.linalg.norm(np.gradient(points, 1./self.config['sample_hz'], axis=0), axis=1)
        value = sparc(speed, self.config['sample_hz'], sm['padlevel'], sm['max_frequency_hz'], sm['amplitude_threshold'])
        if value is None:
            return None
        penalty = 100.*_bounded_bad(-value, -sm['good_sparc'], -sm['bad_sparc'])*sm['segment_penalty_weight']
        return dict(sparc=value, jerk_rms_mps3=jerk_diagnostic(points, grid),
                    duration_s=duration, moving_duration_s=float(np.diff(t)[speeds[start:end] > sm['movement_speed_mps']].sum()), path_m=path, start_sim_time=float(t[0]),
                    end_sim_time=float(t[-1]), penalty_points=penalty)

    def _finish_segment(self, p, channel=None):
        p.provisional_time = -math.inf
        p.provisional_result = None
        names = list(p.motion_buffers) if channel is None else [channel]
        for name in names:
            result = self._segment(p.motion_buffers.get(name, []))
            if result is not None:
                p.segment_count += 1
                p.measured.add('smoothness')
                p.evidence['smoothness'].update(last_segment=result, segment_count=p.segment_count)
                seconds = result['moving_duration_s']
                p.smooth_channel_seconds[name] = p.smooth_channel_seconds.get(name, 0.)+seconds
                p.smooth_channel_integral[name] = p.smooth_channel_integral.get(name, 0.)+seconds*result['penalty_points']
                p.smooth_channel_cost[name] = p.smooth_channel_integral[name]/p.smooth_channel_seconds[name]
                self._event(p, 'smoothness', 'spectral_arc_length', result['sparc'],
                            self.config['smoothness']['good_sparc'], result['penalty_points'],
                            result['end_sim_time'], jerk_rms_mps3=result['jerk_rms_mps3'], channel=name,
                            aggregation='moving-duration weighted mean; worst independent channel',
                            moving_duration_s=seconds)
            p.motion_buffers[name] = []
        p.costs['smoothness'] = max(p.smooth_channel_cost.values(), default=0.)

    def _provisional_segments(self, p):
        now = self.last_time if self.last_time is not None else 0.
        if not self._new_context and now-p.provisional_time < self.config['snapshot_recompute_s']:
            return deepcopy(p.provisional_result)
        results = {name: self._segment(buffer) for name, buffer in p.motion_buffers.items()}
        results = {name: value for name, value in results.items() if value is not None}
        p.provisional_time = now
        if not results:
            p.provisional_result = None
            return None
        costs = dict(p.smooth_channel_cost)
        for name, result in results.items():
            seconds = result['moving_duration_s']
            costs[name] = (p.smooth_channel_integral.get(name, 0.)+seconds*result['penalty_points'])/(p.smooth_channel_seconds.get(name, 0.)+seconds)
        worst = max(costs.values(), default=0.)
        p.provisional_result = dict(channels=results, penalty_points=worst-p.costs['smoothness'])
        return deepcopy(p.provisional_result)

    def _balance(self, sample, p, now, dt):
        if dt <= 0:
            return
        c, robot = self.config['balance'], sample.get('robot', {})
        up, com, vel = _vector(robot.get('pelvis_up')), _vector(robot.get('com_position')), _vector(robot.get('com_velocity'))
        tilt = None if up is None or np.linalg.norm(up) < 1e-9 else math.acos(float(np.clip(up[2]/np.linalg.norm(up), -1., 1.)))
        measured = []
        mode = p.context.get('balance_mode', 'task_posture')
        reference_up = _vector(p.context.get('nominal_pelvis_up', robot.get('nominal_pelvis_up')))
        p.evidence['balance'].update(tilt_rad=tilt, balance_mode=mode,
            torso_tilt_policy='task-bound posture deviation only; world tilt alone is diagnostic')
        if tilt is not None and reference_up is not None and up is not None and p.context.get('posture_reference_calibrated') is True:
            deviation = math.acos(float(np.clip(np.dot(up, reference_up)/max(1e-12, np.linalg.norm(up)*np.linalg.norm(reference_up)), -1., 1.)))
            threshold = p.context.get('maximum_tilt_rad', c['maximum_tilt_rad'])
            measured.append('task_posture_deviation')
            p.evidence['balance']['posture_deviation_rad'] = deviation
            self._event(p, 'balance', 'excess_task_posture_deviation', deviation, threshold,
                        dt*c['penalty_points_per_s']*_bounded_bad(deviation, threshold, c['tilt_zero_rad']), now)
        else:
            p.evidence['balance']['torso_tilt_not_scored_reason'] = 'no calibrated task posture reference; bending and walking are not penalized for world tilt'
        support = robot.get('support_polygon_xy')
        if support is None or len(support) == 0:
            # Older observer traces retain point/line contacts in the raw
            # points but publish an empty polygon for hulls with no area.
            # These are measured degenerate supports, not absent geometry.
            points = robot.get('support_points_xy')
            if points is not None:
                support = points
        feet = robot.get('feet', {})
        feet_available = bool(feet) and all(feet.get(side, {}).get('available', True) is not False
            and isinstance(feet.get(side, {}).get('support_contact'), bool) for side in ('left', 'right'))
        bearing = any(foot.get('support_contact') for foot in feet.values())
        quasi_static = mode != 'dynamic' and vel is not None and np.linalg.norm(vel) <= c['quasi_static_com_speed_mps']
        if support is not None and feet_available and not bearing and len(support) == 0:
            p.unsupported_s += dt
            initial_grace = now-(self.first_time if self.first_time is not None else now) <= c.get('initial_landing_grace_s', .10)
            grace = c.get('initial_landing_grace_s', .10) if initial_grace else c.get('dynamic_flight_grace_s', .35) if mode == 'dynamic' else c.get('support_loss_grace_s', .04)
            measured.append('measured_unsupported_state')
            p.evidence['balance'].update(support_state='no load-bearing feet', unsupported_duration_s=p.unsupported_s,
                initial_landing_grace=initial_grace, unsupported_grace_s=grace)
            if p.unsupported_s > grace:
                self._event(p, 'balance', 'support_lost', p.unsupported_s, grace,
                    dt*c['penalty_points_per_s'], now)
        elif support is not None and len(support):
            self.recoverable.healthy('body_wobble', source='support_lost')
            p.unsupported_s = 0.
            p.evidence['balance'].update(support_state='load-bearing contact', unsupported_duration_s=0., initial_landing_grace=False)
            if quasi_static:
                margin = support_margin(com[:2], support) if com is not None else None
                hull_kind = 'convex contact hull'
                if margin is None and com is not None:
                    # A line/point contact is real but has no positive area.
                    # Its margin is nonpositive distance, never a safe polygon.
                    points = np.asarray(support, float)
                    if points.ndim == 2 and points.shape[1] == 2 and np.isfinite(points).all():
                        distances = np.sum((points[:, None, :]-points[None, :, :])**2, axis=2)
                        first, last = np.unravel_index(np.argmax(distances), distances.shape)
                        a, b = points[first], points[last]
                        edge = b-a
                        projection = a if np.dot(edge,edge) < 1e-12 else a+np.clip(np.dot(com[:2]-a,edge)/np.dot(edge,edge),0.,1.)*edge
                        margin = -float(np.linalg.norm(com[:2]-projection))
                        hull_kind = 'degenerate point/line contact; no positive area'
                if margin is None:
                    p.missing['balance'].add('support_geometry_unavailable')
                else:
                    measured.append('quasi_static_support_margin')
                    p.evidence['balance'].update(support_margin_m=margin, support_hull_kind=hull_kind,
                                                support_state='load-bearing contact')
                    self._event(p, 'balance', 'support_margin', margin, c['minimum_support_margin_m'],
                                dt*c['penalty_points_per_s']*_bounded_bad(-margin, -c['minimum_support_margin_m'], -c['support_margin_zero_m']), now)
        elif quasi_static:
            p.missing['balance'].add('support_geometry_unavailable')
        if vel is None:
            p.missing['balance'].add('com_velocity_unavailable')
        slips = []
        feet = robot.get('feet', {})
        for side in ('left', 'right'):
            foot = feet.get(side, {})
            if foot.get('support_contact'):
                slip = foot.get('slip_speed_mps')
                if _number(slip):
                    slips.append(float(slip))
                    self._event(p, 'balance', 'stance_foot_slip', slip, c['foot_slip_speed_mps'],
                                dt*c['penalty_points_per_s']*_bounded_bad(slip, c['foot_slip_speed_mps'], c['foot_slip_zero_mps']), now, side=side)
                else:
                    p.missing['balance'].add('stance_foot_slip_unavailable')
        if slips:
            measured.append('stance_foot_slip')
        elif not feet:
            p.missing['balance'].add('feet_unavailable')
        if measured:
            p.measured.add('balance')
        p.evidence['balance'].update(measured_subsignals=measured, quasi_static=bool(quasi_static),
                                    dynamic_support_margin_not_scored=not bool(quasi_static),
                                    max_stance_slip_mps=max(slips) if slips else None)

    def _object_relation(self, sample, p, now, dt):
        if dt <= 0:
            return
        cfg = self.config['objectRelation']
        relations = p.context.get('relations')
        if relations is None:
            frames = p.context.get('relation_frames', p.context.get('relationship_frames'))
            if isinstance(frames, str):
                frames = [frames]
            relations = [dict(object_id=p.context.get('object_id'), frame=frame,
                              maintain_contact=bool(p.context.get('maintain_contact')))
                         for frame in (frames or [])]
        if not relations:
            p.evidence['objectRelation']['inactive_reason'] = 'no declared currently expected holding/containment frame'
            if p.context.get('relationship_expected') is True:
                p.missing['objectRelation'].add('required_relationship_binding_unavailable')
            return
        for binding in relations:
            if binding.get('active') is False:
                continue
            object_id, frame = binding.get('object_id'), binding.get('frame')
            identity = str(object_id)+'|'+str(frame)
            p.relation_required.add(identity)
            obj = sample.get('objects', {}).get(object_id, {})
            if not obj or not obj.get('available', True):
                p.missing['objectRelation'].add(identity+':object_unavailable')
                continue
            relation = obj.get('relative_to', {}).get(frame, {})
            if not relation or relation.get('available') is False or relation.get('velocity_available') is False:
                if identity in p.relation_observed:
                    p.missing['objectRelation'].add(identity+':relation_unavailable')
                continue
            pos, rot = _vector(relation.get('position')), _rotation(relation.get('rotation'))
            linear, angular = _norm(relation.get('linear_velocity')), _norm(relation.get('angular_velocity'))
            if linear is None or pos is None:
                p.missing['objectRelation'].add(identity+':linear_unavailable')
                continue
            p.measured.add('objectRelation')
            p.relation_observed.add(identity)
            # Each hand, content and carrier is independent. The anchor follows
            # the established material region, never an approaching hand center.
            anchor = p.relation_anchors.setdefault(identity, (pos.copy(), None if rot is None else rot.copy()))
            drift = float(np.linalg.norm(pos-anchor[0]))
            rotation_drift = _angle(rot, anchor[1])
            severity = max(_bounded_bad(linear, cfg['linear_speed_mps'], cfg['linear_zero_mps']),
                           _bounded_bad(drift, cfg['position_drift_m'], cfg['position_drift_zero_m']))
            if angular is not None:
                severity = max(severity, _bounded_bad(angular, cfg['angular_speed_rps'], cfg['angular_zero_rps']))
            elif not obj.get('soft_body'):
                p.missing['objectRelation'].add(identity+':angular_unavailable')
            if rotation_drift is not None:
                severity = max(severity, _bounded_bad(rotation_drift, cfg['rotation_drift_rad'], cfg['rotation_drift_zero_rad']))
            elif not obj.get('soft_body'):
                p.missing['objectRelation'].add(identity+':rotation_unavailable')
            self._event(p, 'objectRelation', 'relative_motion', severity, 0.,
                        dt*cfg['penalty_points_per_s']*severity, now,
                        object_id=object_id, frame=frame, linear_speed_mps=linear,
                        angular_speed_rps=angular, drift_m=drift, rotation_drift_rad=rotation_drift,
                        thresholds={k: cfg[k] for k in ('linear_speed_mps', 'angular_speed_rps', 'position_drift_m', 'rotation_drift_rad')},
                        value_units='normalized worst violation [0,1]')
            maintained = bool(binding.get('maintain_contact', p.context.get('maintain_contact')))
            contact = relation.get('contact')
            if maintained and contact is False:
                old = max(0., p.relation_missing_s.get(identity, 0.)-cfg['separation_grace_s'])
                p.relation_missing_s[identity] = p.relation_missing_s.get(identity, 0.)+dt
                excess = max(0., p.relation_missing_s[identity]-cfg['separation_grace_s'])-old
                self._event(p, 'objectRelation', 'expected_contact_separation', p.relation_missing_s[identity],
                            cfg['separation_grace_s'], excess*cfg['separation_penalty_points_per_s'], now,
                            object_id=object_id, frame=frame)
            elif contact is True:
                self.recoverable.healthy('regrasp', object_id, source='expected_contact_separation')
                p.relation_missing_s[identity] = 0.
            elif maintained:
                p.missing['objectRelation'].add(identity+':contact_state_unavailable')
            p.evidence['objectRelation'][identity] = dict(object_id=object_id, reference_frame=frame,
                linear_speed_mps=linear, angular_speed_rps=angular, drift_m=drift,
                rotation_drift_rad=rotation_drift, orientation_scored=rotation_drift is not None)

    def _prepare_contacts(self, sample, now, dt):
        """Track each hand/object once per sample, independently of phase changes."""
        contacts = sample.get('contacts', {})
        groups = contacts.get('groups')
        if dt <= 0 or not isinstance(groups, dict) or contacts.get('available') is False or not _number(contacts.get('dt_s')):
            return dict(hands={}, impacts={}, valid=False)
        cfg = self.config['contact']
        window = float(contacts.get('dt_s', 0.))
        if window <= 0:
            return dict(hands={}, impacts={}, valid=False)
        forces = {}
        for group in groups.values():
            body = group.get('robot_body') or ''
            side, obj = group.get('side'), group.get('object_id')
            if (side in ('left', 'right') and obj and group.get('category') in ('hand_object', 'grasp')
                    and (not body or any(v in body for v in ('hand', 'wrist', 'palm')))):
                key = (obj, side)
                forces[key] = forces.get(key, 0.)+float(group.get('normal_impulse_ns', 0.))/window
        hands = {}
        for key in set(forces) | set(self._hand_contacts):
            state = self._hand_contacts.setdefault(key, dict(armed=False, present_since=None,
                absent_since=None, lost=False, previous_force=None))
            present = forces.get(key, 0.) >= cfg.get('minimum_hand_force_n', .5)
            recovered = False
            if present:
                if state['present_since'] is None:
                    state['present_since'] = now-dt
                if now-state['present_since'] >= cfg.get('recovery_confirm_s', .05)-1e-9:
                    recovered = state['lost']
                    state.update(armed=True, lost=False, absent_since=None)
                elif not state['lost']:
                    state['absent_since'] = None
            else:
                state['present_since'] = None
                if state['armed']:
                    if state['absent_since'] is None:
                        state['absent_since'] = now-dt
                    if now-state['absent_since'] > cfg.get('loss_confirm_s', .08)+1e-9:
                        state['lost'] = True
            old_force = state['previous_force']
            variation = (abs(forces.get(key, 0.)-old_force)/max(cfg['force_normalizer_n'], abs(old_force))
                         if old_force is not None and present and not state['lost'] else 0.)
            state['previous_force'] = forces.get(key, 0.) if present else None
            hands[key] = dict(armed=state['armed'], lost=state['lost'], recovered=recovered,
                severity=max(float(state['lost']), min(1., max(0., variation-cfg['force_fluctuation_ratio']))))
        impacts = {}
        impact_groups = {}
        for key, group in groups.items():
            body = group.get('robot_body') or ''
            if (group.get('side') in ('left', 'right') and group.get('object_id')
                    and group.get('category') in ('hand_object', 'grasp')
                    and (not body or any(v in body for v in ('hand', 'wrist', 'palm')))):
                key = '|'.join((group['object_id'], group['side'], 'whole_hand_impact'))
            if key not in impact_groups:
                impact_groups[key] = dict(group)
            else:
                merged = impact_groups[key]
                # Per-part maxima need not be simultaneous: taking their sum
                # would fabricate a force peak absent from the recorded data.
                merged['peak_force_n'] = max(merged.get('peak_force_n', 0.), group.get('peak_force_n', 0.))
                merged['normal_impulse_ns'] = merged.get('normal_impulse_ns', 0.)+group.get('normal_impulse_ns', 0.)
        for key, group in impact_groups.items():
            if group.get('category') in cfg.get('load_support_categories', ['foot_support', 'support']):
                continue
            peak, impulse = group.get('peak_force_n'), group.get('normal_impulse_ns')
            if not _number(peak) or not _number(impulse):
                continue
            state = self._impact_contacts.get(key)
            if state is None or now-state['last'] > cfg.get('impact_release_s', .08)+1e-9:
                state = dict(last=now, peak_cost=0., impulse=0., impulse_cost=0.)
                self._impact_contacts[key] = state
            state['last'] = now
            peak_cost = cfg['peak_event_penalty_points']*_bounded_bad(peak, cfg['peak_force_n'], cfg['peak_force_zero_n'])
            impulse_cost = 0.
            if group.get('category') in cfg['unexpected_categories']:
                state['impulse'] += float(impulse)
                impulse_cost = cfg['unexpected_event_penalty_points']*_bounded_bad(state['impulse'], cfg['unexpected_impulse_ns'], cfg['unexpected_impulse_zero_ns'])
            delta = max(0., peak_cost-state['peak_cost'])+max(0., impulse_cost-state['impulse_cost'])
            state['peak_cost'] = max(state['peak_cost'], peak_cost)
            state['impulse_cost'] = max(state['impulse_cost'], impulse_cost)
            impacts[key] = dict(group=group, cost=delta, abnormal=bool(state['peak_cost'] or state['impulse_cost']))
        # Release old impact state without retaining every body ever contacted.
        self._impact_contacts = {k: v for k, v in self._impact_contacts.items()
                                 if now-v['last'] <= cfg.get('impact_release_s', .08)+1e-9}
        return dict(hands=hands, impacts=impacts, valid=True)

    def _contact_budget(self, p, bucket, amount, now, code, value, threshold, **details):
        cfg = self.config['contact']
        amount = min(max(0., amount), max(0., cfg.get(bucket+'_budget_points', {'loss': 30., 'instability': 30., 'impact': 40.}[bucket])-p.contact_budgets[bucket]))
        p.contact_budgets[bucket] += amount
        self._event(p, 'contact', code, value, threshold, amount, now, budget=bucket, **details)

    def _contact(self, sample, p, now, dt):
        if dt <= 0:
            return
        frame, cfg = self._contact_frame, self.config['contact']
        if not frame.get('valid'):
            p.missing['contact'].add('integrated_contact_window_unavailable')
            return
        self.recoverable.contact_window()
        # Charge events to the current active phase. Completed monitoring phases
        # retain their evidence, without charging the same event a second time.
        active = bool(p.context.get('active')) and not p.complete
        bound = {p.context.get('object_id')} | {v.get('object_id') for v in (p.context.get('relations') or [])}
        hands = {k: v for k, v in frame['hands'].items() if k[0] in bound}
        if active and p.context.get('maintain_contact'):
            for (obj, side), state in hands.items():
                self.recoverable.healthy('regrasp', obj, source='whole_hand_contact_loss')
                if state['lost'] or state['recovered']:
                    self.recoverable.signal('regrasp', object_id=obj, phase_id=p.id,
                        confirmed=bool(state['recovered']), evidence=dict(side=side, lost=state['lost'],
                            recovered=state['recovered'], measurement_code='whole_hand_contact_loss'))
                if state['recovered']:
                    self._contact_budget(p, 'loss', cfg.get('loss_event_penalty_points', 5.), now,
                        'whole_hand_contact_loss', 1., 0., object_id=obj, side=side)
            armed = [v for v in hands.values() if v['armed']]
            if armed:
                p.contact_eligible_s += dt
                p.contact_abnormal_s += dt*max(v['severity'] for v in armed)
                severity = p.contact_abnormal_s/p.contact_eligible_s
                target = cfg.get('instability_budget_points', 30.)*severity
                self._contact_budget(p, 'instability', target-p.contact_budgets['instability'], now,
                    'contact_instability_fraction', severity, 0.)
        unknown = False
        if active:
            for key, event in frame['impacts'].items():
                group = event['group']
                if group.get('object_id') not in bound | {None}:
                    continue
                category = group.get('category')
                if category not in p.context.get('expected_contact_categories', cfg['expected_categories']) and category not in cfg['unexpected_categories']:
                    unknown = True
                    continue
                if event.get('abnormal'):
                    self.recoverable.signal('light_collision', object_id=group.get('object_id'), phase_id=p.id,
                        identity='held_object' if category in ('hand_object', 'grasp') else key,
                        evidence=dict(contact_group=key, category=category,
                            peak_force_n=group['peak_force_n'], threshold_n=cfg['peak_force_n'],
                            impulse_ns=group['normal_impulse_ns']))
                self._contact_budget(p, 'impact', event['cost'], now, 'contact_impact_episode',
                    group['peak_force_n'], cfg['peak_force_n'], contact_group=key,
                    category=category, impulse_ns=group['normal_impulse_ns'])
        if unknown:
            p.missing['contact'].add('contact_classification_or_force_missing')
        p.measured.add('contact')
        p.evidence['contact'].update(grouped_by='object_id/whole_hand/side; 80 ms loss, 50 ms recovery',
            budget_penalty_points=dict(p.contact_budgets),
            eligible_duration_s=p.contact_eligible_s, abnormal_duration_s=p.contact_abnormal_s,
            hands={str(k): dict(v) for k, v in hands.items()})

    def _detail(self, p, key, provisional=None, *, event_limit=None):
        na = self.config.get('na_by_task_phase', {}).get(self.task_id, {}).get(p.id, [])
        evidence = deepcopy(p.evidence[key])
        evidence['accumulated_penalty_points'] = p.costs[key]
        if key == 'smoothness':
            evidence['channel_penalty_points'] = dict(p.smooth_channel_cost)
            evidence['aggregation'] = 'moving-duration weighted mean per channel, then worst channel'
            evidence['channel_moving_seconds'] = dict(p.smooth_channel_seconds)
        if self.mode == 'teleop' and key in ('pathEconomy', 'timeEfficiency'):
            return dict(value=100., status='fixed', reason='teleop policy: fixed 100; counted as one available equal-weight metric', evidence=evidence, penalties=[])
        if key in na:
            return dict(value=None, status='not_applicable', reason='fixed task/phase configuration', evidence=evidence, penalties=[])
        if key in ('pathEconomy', 'timeEfficiency'):
            if p.reference is None:
                return dict(value=None, status='not_measured', reason='no saved successful comparable reference',
                            evidence=dict(reference_diagnostics=[v for v in self._reference_diagnostics if v['phase_id'] == p.id]), penalties=[])
            c = self.config['reference']
            name = 'path_m' if key == 'pathEconomy' else 'duration_s'
            actual = p.path if key == 'pathEconomy' else p.duration
            baseline = p.reference.get(name)
            minimum = c['minimum_path_m'] if key == 'pathEconomy' else c['minimum_duration_s']
            if not _number(baseline) or baseline < minimum or p.start is None:
                return dict(value=None, status='not_measured', reason='reference or actual phase has insufficient movement/duration', evidence={}, penalties=[])
            ratio = actual/float(baseline)
            prefix = 'path' if key == 'pathEconomy' else 'time'
            value = 100.*(1.-_bounded_bad(ratio, c[prefix+'_free_ratio'], c[prefix+'_zero_ratio']))
            evidence.update(actual=actual, reference=baseline, ratio=ratio, units='m' if prefix == 'path' else 's',
                            provisional=not p.complete, selection=deepcopy(p.reference_match), legal_hold_excluded=True)
            penalties = [] if value >= 100 else [dict(sim_time=self.last_time, object_id=p.context.get('object_id'), phase_id=p.id,
                attempt_id=p.context.get('attempt',0), code='reference_'+prefix+'_excess', value=ratio,
                threshold=c[prefix+'_free_ratio'], amount=100.-value)]
            reason = ('指定示范数据集的同任务阶段中位数基准'
                      if p.reference_match.get('policy') == 'dataset_trajectories' else
                      'captured feasible reference, identity-frame initial-state match')
            return dict(value=value, status='measured', reason=reason, evidence=evidence, penalties=penalties)
        measured = key in p.measured or key == 'smoothness' and provisional is not None
        if provisional is not None and key == 'smoothness':
            evidence.update(provisional_segment=provisional, segment_count=p.segment_count)
        missing = sorted(p.missing[key])
        if key == 'objectRelation':
            missing.extend('unmeasured_required_relation:' + identity for identity in sorted(p.relation_required-p.relation_observed))
        if missing:
            evidence['missing_signals'] = missing
        events = p.events[key]
        if event_limit is not None:
            # Live display only: costs still use every measured event. Keep the
            # complete ledger in the accumulator for close()/sealed evidence.
            evidence['penalty_history'] = dict(total_count=len(events),
                displayed_count=min(len(events), event_limit),
                omitted_count=max(0, len(events)-event_limit),
                scope='recent live events; full history in final result')
            events = events[-event_limit:] if event_limit else []
        if not measured or missing:
            return dict(value=None, status='not_measured', reason='; '.join(missing) or 'no meaningful measurement window yet', evidence=evidence, penalties=deepcopy(events))
        cost = p.costs[key] + (provisional['penalty_points'] if provisional is not None and key == 'smoothness' else 0.)
        reason = ('candidate moving-duration weighted smoothness; stationary time excluded' if key == 'smoothness' else
                  'bounded contact event budgets; healthy waiting does not refund penalties' if key == 'contact' else
                  'candidate cumulative penalty; rest does not dilute previous penalties')
        return dict(value=max(0., 100.-cost), status='measured', reason=reason, evidence=evidence, penalties=deepcopy(events))

    def snapshot(self, *, event_limit=None):
        """Measured scores, optionally with bounded live penalty details.

        Limiting the display never trims stored events or changes their costs.
        The default and close() retain complete evidence for replay/audit.
        """
        if event_limit is not None and (type(event_limit) is not int or event_limit < 0):
            raise ValueError('event_limit must be a nonnegative integer or None')
        now = self.last_time if self.last_time is not None else 0.
        if (self._cached is not None and not self._new_context and now == self._cache_time
                and event_limit == getattr(self, '_cache_event_limit', None)):
            return deepcopy(self._cached)
        phase_quality = {}
        for pid in self.config['task_phase_profiles'][self.task_id]:
            p = self._phase(pid)
            provisional = None if self.closed else self._provisional_segments(p)
            details = {key: self._detail(p, key, provisional, event_limit=event_limit) for key in QUALITY_KEYS}
            applied_na = list(self.config.get('na_by_task_phase', {}).get(self.task_id, {}).get(pid, []))
            if self.mode == 'teleop':
                applied_na = [v for v in applied_na if v not in ('pathEconomy', 'timeEfficiency')]
            source = dict(kind='automatic_candidate', calibrated=False, engine_sha256=ENGINE_SHA256, config_sha256=self.config['config_sha256'],
                          mode=self.mode, applied_na=applied_na,
                          reference_sha256=p.reference_match.get('reference_sha256') if p.reference_match else None)
            phase_quality[pid] = dict(components={group: {k: details[k]['value'] for k in keys} for group, keys in GROUPS.items()},
                metric_details=details, quality_source=source,
                phase_stats=dict(start_sim_time=p.start, end_sim_time=p.end, complete=p.complete,
                                 path_m=p.path, duration_s=p.duration, attempts=p.context.get('attempt', 0)))
        # Global summary is conservative; phase scoring consumes phase_quality.
        global_details = {}
        for key in QUALITY_KEYS:
            records = [record['metric_details'][key] for pid, record in phase_quality.items()
                       if self.phases[pid].start is not None or self.phases[pid].complete]
            if not records and self.mode == 'teleop' and key in ('pathEconomy', 'timeEfficiency'):
                records = [dict(value=100., status='fixed')]
            values = [r['value'] for r in records if r['value'] is not None]
            missing = any(r['status'] == 'not_measured' for r in records)
            status = 'not_measured' if missing or not values else ('fixed' if all(r['status']=='fixed' for r in records) else 'measured')
            global_details[key] = dict(value=min(values) if values and not missing else None, status=status,
                                       reason='conservative phase summary; scorer consumes each phase separately')
        refs = sorted(set(p.reference_match['reference_sha256'] for p in self.phases.values() if p.reference_match and p.reference_match.get('reference_sha256')))
        result = dict(schema_version='g1-motion-quality-v1', task_id=self.task_id, mode=self.mode, sim_time=now,
            components={group: {k: global_details[k]['value'] for k in keys} for group, keys in GROUPS.items()},
            metric_details=global_details, phase_quality=phase_quality,
            recoverable_events=self.recoverable.snapshot(),
            recoverable_detection=(self.recoverable.diagnostics() if hasattr(self.recoverable, 'diagnostics')
                                   else {'policy_version': 'recoverable-occurrences-v1'}),
            quality_source=dict(kind='automatic_candidate', calibrated=False, engine_sha256=ENGINE_SHA256, mode=self.mode, config_sha256=self.config['config_sha256']),
            config_sha256=self.config['config_sha256'], reference_sha256=refs,
            coverage=dict(sample_count=self.sample_count, sample_hz=self.config['sample_hz'], sample_gaps=self.gap_count,
                          duplicate_sample_times=self.duplicates, unavailable=deepcopy(self.unavailable),
                          task_phase_count=len(phase_quality), candidate_uncalibrated=True,
                          na_policy='explicit config only; missing signals are not NA'))
        self._cached, self._cache_time, self._new_context = deepcopy(result), now, False
        self._cache_event_limit = event_limit
        return result

    def close(self):
        if not self.closed:
            for p in self.phases.values():
                self._finish_segment(p)
            self.closed = True
            self._new_context = True
        return self.snapshot()


def replay_quality_trace(trace_path, *, mode=None, config=None, reference=None):
    """Replay sealed sample/context events in recorded order without physics."""
    from g1_motion_quality_io import read_trace
    header, samples, events, final = read_trace(trace_path)
    accumulator = MotionQualityAccumulator(header['task_id'], mode=mode or header.get('mode', 'teleop'),
        config=config or header.get('config'), reference=header.get('reference') if reference is None else reference,
        initial_state=header.get('initial_state') or (initial_state_from_sample(samples[0]) if samples else None))
    for event in events:
        if event['type'] == 'sample':
            accumulator.add_sample(event['value'])
        elif event['type'] == 'context':
            accumulator.set_phase_context(event['value'])
    result = accumulator.close()
    recorded_engine = header.get('source_sha256', {}).get('g1_motion_quality.py')
    result['replay_provenance'] = dict(recorded_engine_sha256=recorded_engine, current_engine_sha256=ENGINE_SHA256,
        same_implementation=recorded_engine == ENGINE_SHA256 if recorded_engine is not None else None,
        config_override=config is not None)
    return result


def build_reference_from_trace(trace_path, output_path=None, *, clip_start=None, clip_end=None,
                               epoch=None, episode_index=None, collected=False, discarded=False,
                               outcome=None, initial_state=None, source_dataset=None, coverage_tolerance_s=0.0, config=None):
    """Build a compact reference candidate from NEW sealed quality evidence.

    collected=True means the collector has bound this evidence to an actual
    saved episode. Both clip bounds are mandatory for that operation. A phase
    which started before capture or completed after capture is excluded even
    if the runtime's full epoch was successful. No path is synthesized.
    """
    from g1_motion_quality_io import read_trace
    trace_path = Path(trace_path).resolve()
    header, samples, events, final = read_trace(trace_path)
    if collected and (clip_start is None or clip_end is None or episode_index is None):
        raise ValueError('A saved reference requires episode_index and both recorded sim-time clip bounds')
    if clip_start is not None and not _number(clip_start) or clip_end is not None and not _number(clip_end):
        raise ValueError('Reference clip times must be finite')
    if clip_start is not None and clip_end is not None and clip_end < clip_start:
        raise ValueError('Reference clip end precedes start')
    if not _number(coverage_tolerance_s) or coverage_tolerance_s < 0:
        raise ValueError('Coverage tolerance must be finite and nonnegative')
    declared_epoch = header.get('epoch', header.get('episode_id'))
    sample_epochs = {s.get('epoch') for s in samples if s.get('epoch') is not None}
    if epoch is not None and sample_epochs and sample_epochs != {epoch}:
        raise ValueError('Reference trace epoch does not match saved dataset interval')
    actual_outcome = deepcopy(outcome if outcome is not None else final.get('outcome', final))
    successful = bool(actual_outcome.get('success')) and actual_outcome.get('execution_valid') is True
    successful = successful and actual_outcome.get('terminal') is not False and actual_outcome.get('constraints_ok') is not False
    if actual_outcome.get('terminated') or actual_outcome.get('status') in ('failed', 'invalid', 'record_review', 'no_execution'):
        successful = False
    quality = replay_quality_trace(trace_path, mode='teleop', config=config or header.get('config'))
    low = -math.inf if clip_start is None else float(clip_start)
    high = math.inf if clip_end is None else float(clip_end)
    reference_initial = deepcopy(initial_state or header.get('initial_state') or
                                 (initial_state_from_sample(samples[0]) if samples else None))
    # Offline reference construction alone may trim a proven idle prefix. The
    # online phase clock and autonomous initial-pause penalties are unchanged.
    trim_limits = dict(translation_path_m=1e-5, rotation_path_rad=1e-4,
                       hold_progress_s=1e-6, boundary_time_s=1e-8)
    prefix_trim = dict(applied=False, thresholds=trim_limits,
                       proof_scope='recorded task-point/phase evidence at trace sample resolution',
                       reason='no pre-capture first-stage prefix requiring trimming')
    first_phase = next(iter(quality['phase_quality']))
    first_stats = quality['phase_quality'][first_phase]['phase_stats']
    original_start = first_stats['start_sim_time']
    if collected and original_start is not None and original_start < low-float(coverage_tolerance_s)-1e-9:
        prefix_trim.update(attempted=True, phase_id=first_phase,
            start_sim_time=original_start, end_sim_time=low,
            duration_s=low-original_start, reason='prefix could not be proven idle')
        prefix = [sample for sample in samples
                  if original_start-trim_limits['boundary_time_s'] <= sample['sim_time'] <= low+trim_limits['boundary_time_s']]
        boundary = next((sample for sample in prefix
                         if abs(sample['sim_time']-low) <= trim_limits['boundary_time_s']), None)
        reasons, paths, rotations, previous = [], {}, {}, {}
        max_gap = 0.
        def verify_phase_flags(descriptor, sample_record=False):
            evidence = descriptor.get('evidence', {})
            current = descriptor.get('current', evidence.get('current'))
            if current is True or descriptor.get('complete') is True or descriptor.get('completion_latched') is True:
                reasons.append('phase predicate/current/completion was already achieved before capture')
            if descriptor.get('legal_hold') is True:
                reasons.append('legal hold had already started before capture')
            for key in ('hold_seconds', 'hold_s'):
                value = descriptor.get(key, evidence.get(key))
                if _number(value) and float(value) > trim_limits['hold_progress_s']:
                    reasons.append('phase hold progressed before capture')
            progress = descriptor.get('effective_progress')
            if sample_record and not isinstance(progress, bool):
                reasons.append('effective_progress evidence unavailable')
            elif progress:
                reasons.append('effective task progress occurred before capture')
            if sample_record and current is not False:
                reasons.append('phase current=false evidence unavailable')
        if len(prefix) < 2 or boundary is None or abs(prefix[0]['sim_time']-original_start) > trim_limits['boundary_time_s']:
            reasons.append('exact clip-start sample or complete idle-prefix samples unavailable')
        for index, sample_record in enumerate(prefix):
            if index:
                gap = float(sample_record['sim_time']-prefix[index-1]['sim_time'])
                max_gap = max(max_gap, gap)
                if gap <= 0 or gap > (config or header.get('config') or load_config())['max_sample_gap_s']+1e-9:
                    reasons.append('sampling gap prevents proof of an idle prefix')
            descriptors = _phase_list(sample_record)
            if first_phase not in {descriptor['phase_id'] for descriptor in descriptors}:
                reasons.append('first-stage task-point evidence missing')
            for descriptor in descriptors:
                verify_phase_flags(descriptor, sample_record=True)
                # Inspect the first stage and every other concurrently active
                # relationship; unstarted soft-body rotations are not invented.
                if descriptor['phase_id'] != first_phase and not (descriptor.get('active') or descriptor.get('monitor')):
                    continue
                points = descriptor.get('task_points')
                if not isinstance(points, dict) or not points:
                    point = descriptor.get('task_point')
                    points = {'task': point} if isinstance(point, dict) else {}
                if not points:
                    reasons.append('task-point position/rotation evidence unavailable')
                for channel, point in points.items():
                    identity = descriptor['phase_id']+'|'+str(channel)
                    position = _vector(point.get('position')) if isinstance(point, dict) else None
                    rotation = _rotation(point.get('rotation')) if isinstance(point, dict) else None
                    if position is None or rotation is None:
                        reasons.append('task-point position/rotation evidence unavailable: '+identity)
                        continue
                    if identity in previous:
                        previous_position, previous_rotation = previous[identity]
                        paths[identity] = paths.get(identity, 0.)+float(np.linalg.norm(position-previous_position))
                        rotations[identity] = rotations.get(identity, 0.)+float(_angle(previous_rotation, rotation))
                    else:
                        paths[identity], rotations[identity] = 0., 0.
                    previous[identity] = (position, rotation)
        for event in events:
            if event['type'] != 'context':
                continue
            stamp = event['value'].get('sim_time')
            if _number(stamp) and original_start <= stamp <= low+trim_limits['boundary_time_s']:
                for descriptor in _phase_list(event['value']):
                    verify_phase_flags(descriptor)
        if max(paths.values(), default=0.) > trim_limits['translation_path_m']:
            reasons.append('task-point translation occurred before capture')
        if max(rotations.values(), default=0.) > trim_limits['rotation_path_rad']:
            reasons.append('task-point rotation occurred before capture')
        prefix_trim.update(sample_count=len(prefix), maximum_sample_gap_s=max_gap,
                           translation_path_by_channel_m=paths, rotation_path_by_channel_rad=rotations)
        if boundary is not None and not reasons:
            updated = deepcopy(reference_initial or {})
            robot = boundary.get('robot', {})
            position, rotation = _vector(robot.get('pelvis_position')), _rotation(robot.get('pelvis_rotation'))
            joints = robot.get('joint_positions')
            if position is None or rotation is None or joints is None or not np.isfinite(np.asarray(joints, float)).all():
                reasons.append('actual clip-start robot state unavailable')
            else:
                updated.setdefault('robot', {}).update(position=position.tolist(), rotation=rotation.tolist(),
                                                       joint_positions=deepcopy(joints))
            for object_id, old_object in (reference_initial or {}).get('objects', {}).items():
                actual = boundary.get('objects', {}).get(object_id, {})
                actual_position, actual_rotation = _pose(actual)
                if actual_position is None or (actual_rotation is None and not old_object.get('soft_body')):
                    reasons.append('actual clip-start object state unavailable: '+object_id)
                    continue
                updated['objects'][object_id].update(position=actual_position.tolist(),
                    rotation=None if actual_rotation is None else actual_rotation.tolist())
            for goal_id, goal in updated.get('goals', {}).items():
                if not goal.get('movable'):
                    continue
                object_id = str(goal.get('frame', 'object:'+goal_id)).removeprefix('object:')
                before = (reference_initial or {}).get('objects', {}).get(object_id, {})
                after = updated.get('objects', {}).get(object_id, {})
                p0, r0 = _pose(before); p1, r1 = _pose(after); pg, rg = _pose(goal)
                if any(value is None for value in (p0, r0, p1, r1, pg, rg)):
                    reasons.append('movable goal clip-start frame unavailable: '+goal_id)
                else:
                    goal.update(position=(p1+r1@r0.T@(pg-p0)).tolist(), rotation=(r1@r0.T@rg).tolist())
            if not reasons:
                accumulator = MotionQualityAccumulator(header['task_id'], mode='teleop',
                    config=config or header.get('config'), initial_state=updated)
                for event in events:
                    value = event['value']
                    stamp = value.get('sim_time')
                    if not _number(stamp) or stamp < low-trim_limits['boundary_time_s']:
                        continue
                    if event['type'] == 'sample':
                        accumulator.add_sample(value)
                    elif event['type'] == 'context':
                        accumulator.set_phase_context(value)
                quality = accumulator.close()
                reference_initial = updated
                prefix_trim.update(applied=True, reason='only a trace-proven static initialization/wait prefix was removed',
                    replay_start_sim_time=float(boundary['sim_time']),
                    original_initial_state_sha256=_digest(initial_state or header.get('initial_state')),
                    reference_initial_state_sha256=_digest(reference_initial))
        if reasons:
            prefix_trim['reason'] = '; '.join(sorted(set(reasons)))
    phases, excluded = {}, {}
    for pid, record in quality['phase_quality'].items():
        stats = record['phase_stats']
        start, end = stats['start_sim_time'], stats['end_sim_time']
        if not stats['complete'] or start is None or end is None:
            excluded[pid] = 'phase was not observed active and completed'
        elif start < low-float(coverage_tolerance_s)-1e-9 or end > high+float(coverage_tolerance_s)+1e-9:
            excluded[pid] = 'phase not completely covered by saved collection interval'
        elif quality['coverage']['sample_gaps']:
            excluded[pid] = 'trace contains sampling gaps; not a complete efficient reference'
        else:
            phases[pid] = dict(path_m=stats['path_m'], duration_s=stats['duration_s'],
                               start_sim_time=start, end_sim_time=end, complete=True,
                               attempts=stats['attempts'], task_frame='recorded_world_identity',
                               boundary_coverage=dict(start_before_clip_s=max(0., low-start),
                                   end_after_clip_s=max(0., end-high), tolerance_s=float(coverage_tolerance_s)))
    output_path = Path(output_path).resolve() if output_path is not None else None
    import os
    trace_relative = os.path.relpath(trace_path, output_path.parent) if output_path is not None else str(trace_path)
    result = dict(schema_version='g1-motion-quality-reference-v1', task_id=header['task_id'],
        eligible=bool(collected and not discarded and successful and phases),
        collected=bool(collected), bound_to_collection=bool(collected), discarded=bool(discarded),
        successful=successful, episode_index=episode_index,
        epoch=epoch if epoch is not None else (next(iter(sample_epochs)) if len(sample_epochs) == 1 else declared_epoch),
        clip_start=clip_start, clip_end=clip_end, coverage_tolerance_s=float(coverage_tolerance_s),
        initial_state=reference_initial, prefix_trim=prefix_trim,
        phases=phases, excluded_phases=excluded,
        trace=dict(path=trace_relative, sha256=_file_hash(trace_path)),
        source_dataset=str(source_dataset) if source_dataset is not None else None,
        config_sha256=quality['config_sha256'], engine_sha256=ENGINE_SHA256,
        source_trace_engine_sha256=header.get('source_sha256', {}).get('g1_motion_quality.py'), outcome={key: actual_outcome.get(key) for key in
            ('success','execution_valid','terminal','constraints_ok','terminated','status','episode_id')},
        matching_rule='identity_only; bounded actual initial poses; fixed goals and bindings unchanged',
        notes=['Runtime candidates are ineligible until collector binds actual saved time bounds.',
               'A discarded or unsuccessful demonstration is never an efficiency reference.'])
    result['reference_sha256'] = _digest(result)
    if output_path is not None:
        from g1_motion_quality_io import atomic_json
        atomic_json(output_path, result)
    return result


def load_reference_bank(path, task_id=None):
    """Discover portable bound references; reject damaged artifacts explicitly.

    An absent/default dataset directory yields an empty bank. Existing malformed
    eligible reference files raise ValueError instead of silently passing them.
    The returned bank contains compact summaries, never raw sample arrays.
    """
    root = Path(path)
    if not root.exists():
        return []
    if root.is_file():
        paths = [root]
    elif root.name == 'episodes':
        paths = sorted(root.glob('*/reference.json'))
    else:
        paths = sorted(set(root.glob('meta/motion_quality/episodes/*/reference.json')) |
                       set(root.glob('*/meta/motion_quality/episodes/*/reference.json')))
    bank = []
    for reference_path in paths:
        reference = json.loads(reference_path.read_text())
        if reference.get('schema_version') != 'g1-motion-quality-reference-v1':
            raise ValueError(f'Unsupported quality reference: {reference_path}')
        if task_id is not None and reference.get('task_id') != task_id:
            continue
        if not reference.get('eligible'):
            continue
        if not reference.get('collected') or not reference.get('bound_to_collection') or reference.get('discarded') or not reference.get('successful'):
            raise ValueError(f'Unbound/failed reference marked eligible: {reference_path}')
        expected = reference.pop('reference_sha256', None)
        if expected is None or _digest(reference) != expected:
            raise ValueError(f'Reference content hash mismatch: {reference_path}')
        reference['reference_sha256'] = expected
        trace = reference.get('trace', {})
        trace_path = (reference_path.parent / trace.get('path', '')).resolve()
        if not trace_path.is_file() or _file_hash(trace_path) != trace.get('sha256'):
            raise ValueError(f'Reference trace hash mismatch: {reference_path}')
        # Verify a real final seal and no trailing/NaN records, not just a digest.
        from g1_motion_quality_io import read_trace
        read_trace(trace_path)
        reference['artifact_path'] = str(reference_path.resolve())
        bank.append(reference)
    return bank

# Fullspeed efficiency compares executed physical steps against frozen references.
import g1_step_efficiency as _step_efficiency
ENGINE_SHA256=hashlib.sha256(Path(__file__).read_bytes()+Path(_step_efficiency.__file__).read_bytes()).hexdigest()
MotionQualityAccumulator=_step_efficiency.install(MotionQualityAccumulator)
