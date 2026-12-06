"""Outcome aggregation ONLY. No simulator, contact detector, or video analysis.

The caller must validate bindings, compute physical predicates using the rule
protocol, and supply evidence-backed true/false/unknown facts chronologically.
No file in this proposal is imported by the local Benchmark.
"""
import math


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


class VerdictReference:
    def __init__(self, task, *, deadline_s, candidate_ids=()):
        if not finite_number(deadline_s) or deadline_s <= 0:
            raise ValueError('An explicit positive episode deadline is required')
        self.task = task
        self.deadline = deadline_s
        self.candidate_ids = set(candidate_ids)
        self.last_time = -1.
        self.locked = None

    def update(self, at_s, facts, *, initialization_valid, bindings_valid,
               execution_valid, irreversible_failure, guards=None,
               trace_coverage_complete=False, end_reason=None, candidate_id=None):
        """facts: {condition_id: {value: bool|None, evidence: [ref],
        interval_s: [begin,end] OR event_time_s: t, entity_id?: id}}.

        Positive state intervals certify the complete interval, not just its
        endpoints. External adapters must not hide sampling gaps inside them.
        All validity/guard values must be measured/certified, never default true.
        """
        if not finite_number(at_s) or at_s < self.last_time or at_s < 0:
            raise ValueError('Samples must have finite, nondecreasing times')
        if end_reason not in (None, 'deadline', 'manual', 'system_error'):
            raise ValueError('Unknown termination reason')
        if type(trace_coverage_complete) is not bool:
            raise ValueError('Trace coverage must be certified explicitly as a boolean')
        self.last_time = at_s
        if self.locked is not None:
            return dict(self.locked)
        flags = [initialization_valid, bindings_valid, execution_valid, irreversible_failure]
        guards = guards or {}
        flags += [guards.get(g) for g in self.task['safety_guards']]
        if any(v is not None and type(v) is not bool for v in flags):
            raise ValueError('Validity and guard flags are boolean or unknown')

        def result(status, reasons, completed_at=None):
            row = dict(task_id=self.task['id'], status=status,
                       success=True if status=='SUCCESS' else False if status=='FAILURE' else None,
                       completed_at_s=completed_at, reasons=reasons)
            if status in ('SUCCESS', 'FAILURE', 'INVALID'):
                self.locked = row
            return dict(row)

        if False in (initialization_valid, bindings_valid, execution_valid) or end_reason=='system_error':
            return result('INVALID', ['invalid_initialization_binding_or_execution'])
        unresolved = []
        if None in (initialization_valid, bindings_valid, execution_valid):
            unresolved.append('validity_not_certified')
        if irreversible_failure is True:
            if unresolved:
                return result('REVIEW', unresolved)
            return result('FAILURE', ['confirmed_irreversible_failure'])
        if irreversible_failure is None:
            unresolved.append('irreversible_failure_monitor_unknown')
        for g in self.task['safety_guards']:
            if guards.get(g) is False:
                return result('REVIEW', unresolved) if unresolved else result('FAILURE', [g])
            if guards.get(g) is None:
                unresolved.append(g)

        begin, end = 0., min(at_s, self.deadline)
        events = []
        false_conditions = []
        for condition in self.task['success_all']:
            key = condition['id']
            fact = facts.get(key, {})
            value = fact.get('value')
            if value is not None and type(value) is not bool:
                raise ValueError('Condition values are boolean or unknown')
            refs = fact.get('evidence')
            if (value is None or not isinstance(refs, list) or not refs
                    or not all(isinstance(ref, str) and ref.strip() for ref in refs)):
                unresolved.append(key)
                continue
            if value is False:
                false_conditions.append(key)
                continue
            if condition.get('same_entity_group'):
                if (candidate_id not in self.candidate_ids
                        or fact.get('entity_id') != candidate_id):
                    unresolved.append(key+':candidate_identity')
            if condition['kind']=='event':
                when = fact.get('event_time_s')
                if not finite_number(when) or not 0. <= when <= at_s:
                    unresolved.append(key+':event_timestamp')
                elif when > self.deadline:
                    false_conditions.append(key+':after_deadline')
                else:
                    events.append(when)
            else:
                interval = fact.get('interval_s')
                if (not isinstance(interval, (list, tuple)) or len(interval)!=2
                        or not all(finite_number(t) for t in interval)
                        or not 0. <= interval[0] <= interval[1] <= at_s):
                    unresolved.append(key+':state_interval')
                else:
                    begin, end = max(begin, interval[0]), min(end, interval[1])
        candidate_time = max([begin+self.task['confirmation_s'], *events])
        sufficient = candidate_time <= end+1e-9
        if not unresolved and not false_conditions and sufficient:
            return result('SUCCESS', ['all_outcome_conditions_proven'], candidate_time)
        deadline_reached = at_s >= self.deadline
        if unresolved:
            return result('REVIEW', sorted(set(unresolved)))
        if end_reason=='manual' and not deadline_reached:
            return result('REVIEW', ['manual_truncation_before_budget'])
        if end_reason=='deadline' and not deadline_reached:
            return result('REVIEW', ['declared_deadline_conflicts_with_manifest'])
        if deadline_reached:
            if not trace_coverage_complete:
                return result('REVIEW', ['cannot_exclude_missed_prior_success_window'])
            return result('FAILURE', false_conditions or ['confirmation_window_too_short'])
        return result('RUNNING', false_conditions or ['confirmation_window_too_short'])
