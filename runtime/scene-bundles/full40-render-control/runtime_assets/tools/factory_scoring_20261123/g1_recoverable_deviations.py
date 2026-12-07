"""Deterministic occurrence counting, separate from existing F/B metrics.

An event is a confirmed physical interval, never a frame or a phase transition.
Missing samples cannot establish recovery. Events are append-only; reset creates
a new tracker. TaskScorer alone assigns the fixed aggregate point deduction.
"""
from copy import deepcopy
import math

POLICY_VERSION = 'recoverable-occurrences-v1'
DEFAULTS = dict(confirm_s=.15, recovery_s=.25, route_backtrack_m=.05,
                route_min_forward_m=.05, route_alignment_cos=-.5)
REASONS = {'body_wobble': '身体短暂失稳或承重脚滑动',
           'object_instability': '持物关系发生滑移或晃动',
           'regrasp': '已建立的持物接触中断或重新抓握',
           'pause': '应推进任务时出现非规定停顿',
           'route_correction': '运输路径出现超过阈值的回撤修正',
           'light_collision': '发生未达到终止阈值的异常接触冲击'}
FAMILIES = {'body_wobble': 'body', 'object_instability': 'handling',
            'regrasp': 'handling', 'pause': 'pause',
            'route_correction': 'route', 'light_collision': 'impact'}


class RecoverableDeviationTracker:
    def __init__(self, task_id, config=None):
        self.task_id = task_id
        self.config = dict(DEFAULTS, **(config or {}))
        for key in DEFAULTS:
            if not isinstance(self.config[key], (float, int)) or not math.isfinite(self.config[key]):
                raise ValueError('Nonfinite recoverable event threshold: '+key)
        if any(self.config[k] < 0 for k in ('confirm_s', 'recovery_s', 'route_backtrack_m', 'route_min_forward_m')):
            raise ValueError('Negative recoverable event threshold')
        self.events, self.states, self.routes = [], {}, {}
        self.now, self.dt, self.valid = None, 0., False
        self.seen = set()
        self.observed = set()
        self.healthy_sources = {}

    def begin_sample(self, now, dt, *, valid=True):
        self.now, self.dt, self.valid = float(now), max(0., float(dt)), bool(valid)
        self.seen = set()
        self.observed = set()
        self.healthy_sources = {}
        if not valid:
            # Neither unknown time nor missing input establishes a recovery.
            for state in self.states.values():
                if not state['open']:
                    state['bad_s'] = 0.
                    state['since'] = None
            self.routes.clear()

    def signal(self, code, *, object_id=None, phase_id=None, evidence=None,
               confirmed=False, identity=None):
        if not self.valid:
            return
        family = FAMILIES[code]
        obj = 'g1' if family == 'body' else object_id
        key = (family, str(obj), str(identity) if identity is not None else '')
        self.observed.add(key)
        state = self.states.setdefault(key, dict(open=False, bad_s=0., healthy_s=0., since=None, sources=set()))
        state['sources'].add((evidence or {}).get('measurement_code', code))
        if key not in self.seen:
            state['bad_s'] += self.dt
        self.seen.add(key)
        state['healthy_s'] = 0.
        if state['since'] is None:
            state['since'] = self.now
        confirmation = 0. if code in ('pause', 'light_collision', 'route_correction') else self.config['confirm_s']
        if not state['open'] and (confirmed or state['bad_s']+1e-9 >= confirmation):
            event = dict(event_id=f'{self.task_id}:recoverable:{len(self.events)+1:06d}',
                         code=code, reason=REASONS[code], sim_time=self.now,
                         start_sim_time=state['since'], phase_id=phase_id, object_id=obj,
                         evidence=dict(evidence or {}, occurrence_policy=POLICY_VERSION,
                                       confirmation_s=confirmation, recovery_s=self.config['recovery_s']))
            self.events.append(deepcopy(event))
            state['open'] = True

    def end_sample(self):
        if not self.valid:
            return
        for key, state in self.states.items():
            if (key in self.seen or key not in self.observed
                    or not state['sources'].issubset(self.healthy_sources.get(key, set()))):
                continue
            state['healthy_s'] += self.dt
            if not state['open'] or state['healthy_s']+1e-9 >= self.config['recovery_s']:
                state.update(open=False, bad_s=0., since=None, sources=set())

    def healthy(self, code, object_id=None, *, identity=None, source=None):
        family = FAMILIES[code]
        obj = 'g1' if family == 'body' else object_id
        key = (family, str(obj), str(identity) if identity is not None else '')
        self.observed.add(key)
        self.healthy_sources.setdefault(key, set()).add(source or code)

    def contact_window(self):
        # A valid integrated contact window explicitly observes absence too.
        self.observed.update(key for key in self.states if key[0] == 'impact')
        for key in self.states:
            if key[0] == 'impact':
                self.healthy_sources.setdefault(key, set()).add('light_collision')

    def measurement(self, code, *, object_id, phase_id, value, threshold, details, abnormal=True):
        """Reuse established metric conditions; do not invent new physics tests."""
        mapped = {'excess_task_posture_deviation': 'body_wobble', 'support_lost': 'body_wobble',
                  'support_margin': 'body_wobble', 'stance_foot_slip': 'body_wobble',
                  'relative_motion': 'object_instability', 'expected_contact_separation': 'regrasp',
                  'unintended_pause': 'pause'}.get(code)
        if mapped:
            self.healthy(mapped, object_id, source=code)
            if abnormal:
                self.signal(mapped, object_id=object_id, phase_id=phase_id,
                            evidence=dict(measurement_code=code, value=value, threshold=threshold, **details))

    def route(self, descriptor, point):
        """Detect explicit transport backtracking, not curves or wrist alignment.

        Requires >=5 cm of established travel followed by >=5 cm projected
        backwards (>120 degree reversal). Legal holds, acquisition, insertion,
        release, rotation and articulation are outside this detector.
        """
        if (not self.valid or descriptor.get('kind') not in ('near', 'push_enter', 'cross')
                or not descriptor.get('active') or descriptor.get('complete')
                or descriptor.get('legal_hold') or descriptor.get('legal_release')
                or descriptor.get('motion_expected') is False or point is None):
            return
        p = tuple(float(v) for v in point)
        if len(p) != 3 or not all(math.isfinite(v) for v in p):
            return
        obj, pid = descriptor.get('object_id'), descriptor.get('phase_id')
        self.healthy('route_correction', obj)
        key = (str(obj), str(pid))
        state = self.routes.get(key)
        if state is None:
            self.routes[key] = dict(origin=p, last=p, direction=None, retreat=0., active=False)
            return
        delta = tuple(a-b for a, b in zip(p, state['last']))
        distance = math.sqrt(sum(v*v for v in delta))
        state['last'] = p
        if state['direction'] is None:
            vector = tuple(a-b for a, b in zip(p, state['origin']))
            length = math.sqrt(sum(v*v for v in vector))
            if length >= self.config['route_min_forward_m']:
                state['direction'] = tuple(v/length for v in vector)
            return
        if distance > 1e-9:
            projection = sum(v*d for v, d in zip(delta, state['direction']))
            if projection/distance < self.config['route_alignment_cos']:
                state['retreat'] += -projection
            elif projection > 0:
                state['retreat'] = max(0., state['retreat']-projection)
            # Ordinary forward turns update the established direction gradually.
            if projection >= 0 and not state['active']:
                mixed = tuple(.8*d+.2*v/distance for d, v in zip(state['direction'], delta))
                norm = math.sqrt(sum(v*v for v in mixed))
                state['direction'] = tuple(v/norm for v in mixed)
        state['active'] = state['retreat']+1e-9 >= self.config['route_backtrack_m']
        if state['active']:
            self.signal('route_correction', object_id=obj, phase_id=pid,
                        evidence={'backtrack_m': state['retreat'], 'threshold_m': self.config['route_backtrack_m'],
                                  'detector': 'transport reversal; not a straight-line optimal-path comparison'})

    def snapshot(self):
        return deepcopy(self.events)


REGRASP_POLICY_VERSION = 'regrasp-repickup-only-v2'
REGRASP_DEFAULTS = dict(grasp_confirm_s=.15, loss_confirm_s=.15,
                        reacquire_confirm_s=.25, support_confirm_s=.15,
                        minimum_contact_force_n=.5, minimum_relift_m=.02,
                        minimum_support_weight_fraction=.15)


class RegraspOnlyTracker:
    """Object-level completed retry cycles. Legacy metric hooks never charge.

    The first established grasp is free. A lost required grasp only becomes an
    event after a measured sustained re-acquisition. A supported re-pickup
    supersedes its regrasp, and only completes after an actual second lift.
    Unknown input breaks the observable chain; it cannot prove a retry.
    """
    def __init__(self, task_id, config=None):
        self.task_id = task_id
        self.config = dict(REGRASP_DEFAULTS, **(config or {}))
        for key in REGRASP_DEFAULTS:
            value = self.config[key]
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError('Invalid regrasp threshold: '+key)
        self.events, self.states = [], {}
        self.waived_events = []
        self._event_sequence = 0
        self.fee_waivers = deepcopy(self.config.get('event_fee_waivers', []))
        if not isinstance(self.fee_waivers, list):
            raise ValueError('event_fee_waivers must be an explicit policy list')
        for waiver in self.fee_waivers:
            if (not isinstance(waiver, dict)
                    or (waiver.get('task_id'), waiver.get('phase_id'), waiver.get('code'))
                       not in (('H03', 'H03-03', 'repickup'), ('H04', 'H04-03', 'repickup'))
                    or not isinstance(waiver.get('reason'), str) or not waiver['reason'].strip()):
                raise ValueError('Only the explicit soap-placement repickup fee waiver is supported')
        self.now, self.dt, self.valid = None, 0., False
        self.legacy_samples = 0
        self.raw_samples = 0
        self.unavailable_samples = 0

    def begin_sample(self, now, dt, *, valid=True):
        self.now, self.dt, self.valid = float(now), max(0., float(dt)), bool(valid)
        if not self.valid:
            self.states.clear()

    # The seven original quality metrics still run, but cannot produce v2 fees.
    def measurement(self, *args, **kwargs): pass
    def healthy(self, *args, **kwargs): pass
    def contact_window(self, *args, **kwargs): pass
    def signal(self, *args, **kwargs): pass
    def route(self, *args, **kwargs): pass
    def end_sample(self): pass

    @staticmethod
    def _number(value):
        return isinstance(value, (int, float)) and math.isfinite(value)

    def _emit(self, state, code, obj, phase, evidence):
        self._event_sequence += 1
        event = dict(
            event_id=f'{self.task_id}:regrasp:{self._event_sequence:06d}',
            code=code, reason=('原有抓持中断后重新抓稳物体' if code == 'regrasp'
                               else '已经拿起的物体重新落到支撑面后再次拿起'),
            object_id=obj, phase_id=phase.get('phase_id'), sim_time=self.now,
            start_sim_time=state.get('loss_start') or state.get('rest_start') or self.now,
            evidence=dict(occurrence_policy=REGRASP_POLICY_VERSION,
                required_sides=state['required_sides'],
                loss_confirm_s=self.config['loss_confirm_s'],
                reacquire_confirm_s=self.config['reacquire_confirm_s'], **evidence))
        waiver = next((policy for policy in self.fee_waivers
                       if (policy['task_id'], policy['phase_id'], policy['code'])
                       == (self.task_id, phase.get('phase_id'), code)), None)
        if waiver is None:
            self.events.append(event)
        else:
            event.update(fee_policy='waived', penalty_points=0.,
                         waiver_reason=waiver['reason'], waiver_policy=deepcopy(waiver))
            self.waived_events.append(event)
        # A waived occurrence consumes the same completed physical retry cycle;
        # it must not be rediscovered or charged after a later phase transition.
        state.update(lost=False, loss_s=0., loss_start=None, reacquire_s=0.,
                     resting=False, rest_s=0., rest_start=None, lift_s=0.)

    def observe_sample(self, sample):
        if not self.valid:
            return
        phases = sample.get('phases', [])
        if isinstance(phases, dict):
            phases = [dict(p, phase_id=key) for key, p in phases.items()]
        by_object = {}
        for phase in phases:
            if phase.get('object_id') and (phase.get('active') or phase.get('monitor')
                                         or phase.get('complete')):
                by_object.setdefault(phase['object_id'], []).append(phase)
        for obj in set(self.states)-set(by_object):
            self.states.pop(obj)
        for obj, descriptors in by_object.items():
            # The task observer, not a generic lack of contact, declares release.
            if any(p.get('planned_release') or (p.get('current') and p.get('kind')
                   in ('place', 'upright_release', 'magnet')) for p in descriptors):
                self.states.pop(obj, None)
                continue
            relevant = [p for p in descriptors if p.get('hand_requirement') != 'none'
                        and p.get('kind') not in ('push_contact', 'push_enter', 'cross',
                            'cross_stable', 'pedal', 'pedal_release')]
            if not relevant:
                self.states.pop(obj, None)
                continue
            phase = next((p for p in relevant if p.get('active')), relevant[-1])
            value = sample.get('objects', {}).get(obj, {})
            facts = value.get('grasp_support')
            if value.get('available') is False or (facts is not None and not facts.get('available')):
                self.unavailable_samples += 1
                self.states.pop(obj, None)
                continue
            if facts is None:
                # Legacy evidence can prove contact continuity, not support/lift.
                if not sample.get('contacts', {}).get('available') or 'contacted_hands' not in value:
                    self.unavailable_samples += 1
                    self.states.pop(obj, None)
                    continue
                sides = set(value['contacted_hands'])
                support = None
                self.legacy_samples += 1
            else:
                forces = facts.get('arm_normal_force_n')
                if not isinstance(forces, dict):
                    self.unavailable_samples += 1
                    self.states.pop(obj, None)
                    continue
                self.raw_samples += 1
                threshold = max(self.config['minimum_contact_force_n'], facts.get('minimum_contact_force_n', 0.))
                sides = {s for s in facts.get('arm_contact_sides', [])
                         if self._number(forces.get(s)) and forces[s] >= threshold}
                support = facts.get('externally_supported')
                if (facts.get('root_motion_type') in ('fixed', 'articulated')
                        and any(p.get('kind') in ('handle', 'open', 'open_any') for p in relevant)):
                    sides &= set(facts.get('handle_contact_sides', []))
            requirement = 'both' if any(p.get('hand_requirement') == 'both' for p in relevant) else 'one'
            state = self.states.setdefault(obj, dict(armed=False, grasp_s=0., loss_s=0.,
                reacquire_s=0., lost=False, loss_start=None, airborne=False, air_s=0.,
                resting=False, rest_s=0., rest_start=None, rest_z=None, lift_s=0.,
                peak_z=None, required_sides=['left', 'right'] if requirement == 'both' else ['either']))
            grasped = {'left', 'right'}.issubset(sides) if state['required_sides'] != ['either'] else bool(sides)
            established = any(p.get('current') or p.get('completion_latched') or p.get('complete')
                              for p in relevant if p.get('kind') in ('contact', 'handle', 'acquire', 'hold'))
            # Some atlas tasks only expose a final place/open stage. Their
            # actual grasp must be proved from physics, not a fabricated stage.
            if facts is not None:
                loads = facts.get('side_upward_load_n') or {}
                weight = facts.get('weight_n')
                load = sum(max(0., v) for side, v in loads.items()
                           if side in sides and self._number(v))
                carrying = (support is False and facts.get('root_motion_type') in ('free', 'flex')
                    and facts.get('independent_free_root') is not False
                    and self._number(weight) and weight > 0
                    and load >= max(self.config['minimum_contact_force_n'], .5*weight))
                handles = set(facts.get('handle_contact_sides', [])) & sides
                handle_grip = ({'left', 'right'}.issubset(handles)
                               if state['required_sides'] != ['either'] else bool(handles))
                established |= carrying or (handle_grip and any(p.get('kind')
                    in ('handle', 'open', 'open_any') for p in relevant))
            if not state['armed']:
                state['grasp_s'] = state['grasp_s']+self.dt if grasped and established else 0.
                if state['grasp_s']+1e-9 < self.config['grasp_confirm_s']:
                    continue
                state['armed'] = True
            position = value.get('position')
            z = position[2] if isinstance(position, (list, tuple)) and len(position) == 3 else None
            z = float(z) if self._number(z) else None
            liftable = (facts is not None and facts.get('root_motion_type') in ('free', 'flex')
                        and facts.get('independent_free_root') is not False)
            if liftable and support is False and grasped:
                state['air_s'] += self.dt
                if state['air_s']+1e-9 >= self.config['support_confirm_s']:
                    state['airborne'] = True
                    if z is not None:
                        state['peak_z'] = z if state['peak_z'] is None else max(z, state['peak_z'])
            else:
                state['air_s'] = 0.
            force_z = facts.get('external_support_force_z_n') if facts else None
            weight = facts.get('weight_n') if facts else None
            supported_load = (support is True and self._number(force_z) and self._number(weight)
                and force_z >= max(self.config['minimum_contact_force_n'],
                                  weight*self.config['minimum_support_weight_fraction']))
            lowered = (z is not None and state['peak_z'] is not None
                       and state['peak_z']-z+1e-9 >= self.config['minimum_relift_m'])
            if liftable and state['airborne'] and supported_load and lowered:
                state['rest_s'] += self.dt
                if state['rest_s']+1e-9 >= self.config['support_confirm_s']:
                    if not state['resting']:
                        state['rest_start'] = self.now-state['rest_s']
                    state.update(resting=True, rest_z=z)
            else:
                state['rest_s'] = 0.
            if not grasped:
                if not state['loss_s']:
                    state['loss_start'] = self.now
                state['loss_s'] += self.dt
                state['reacquire_s'] = 0.
                state['lost'] |= state['loss_s']+1e-9 >= self.config['loss_confirm_s']
            else:
                state['loss_s'] = 0.
                state['reacquire_s'] += self.dt
            if state['resting']:
                relift = (support is False and grasped and z is not None
                          and z-state['rest_z']+1e-9 >= self.config['minimum_relift_m'])
                state['lift_s'] = state['lift_s']+self.dt if relift else 0.
                if (state['lift_s']+1e-9 >= self.config['support_confirm_s']
                        and state['reacquire_s']+1e-9 >= self.config['reacquire_confirm_s']):
                    self._emit(state, 'repickup', obj, phase,
                               dict(rest_height_m=state['rest_z'], relift_height_m=z,
                                    support_evidence='measured external load then unsupported lift'))
                    state['peak_z'] = z
            elif state['lost'] and grasped and state['reacquire_s']+1e-9 >= self.config['reacquire_confirm_s']:
                self._emit(state, 'regrasp', obj, phase,
                           dict(contact_sides=sorted(sides), support_available=support is not None,
                                evidence_source='raw_grasp_support' if facts else 'legacy_contact_and_phase'))

    def snapshot(self):
        return deepcopy(self.events)

    def diagnostics(self):
        result = dict(policy_version=REGRASP_POLICY_VERSION,
            raw_object_samples=self.raw_samples, legacy_contact_only_object_samples=self.legacy_samples,
            unavailable_object_samples=self.unavailable_samples,
            legacy_limitation='Legacy contact-only samples cannot prove supported put-down and re-lift.',
            unknown_policy='Missing measurements cannot establish a retry or a recovery.')
        if self.fee_waivers:
            result.update(event_fee_waivers=deepcopy(self.fee_waivers),
                          waived_event_count=len(self.waived_events),
                          waived_events=deepcopy(self.waived_events))
        return result
