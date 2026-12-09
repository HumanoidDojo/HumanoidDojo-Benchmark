"""Phase-completion scoring; physical verdicts are supplied by task observers.

Quality measurements remain diagnostic evidence, never score multipliers.
Archive callers must pass a copy. Unknown completion is not a zero-score failure.
"""
import math
VERSION = 'phase-completion-v1-20261203'

def finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)

def aggregate(s):
    phases = s.get('phases') or []
    budgets_ok = bool(phases) and all(finite(p.get('budget')) and p['budget'] >= 0 for p in phases)
    budgets_ok = budgets_ok and math.isclose(sum(p['budget'] for p in phases), 100., abs_tol=1e-6)
    for p in phases:
        c = p.get('complete')
        p['score'] = (float(p['budget']) if c is True else 0. if c is False else None) if budgets_ok else None
        p['estimated_score'] = p['score']
        for key in ('dual_quality', 'process_F_contribution', 'process_B_contribution'):
            p.pop(key, None)
    known = sum(p['score'] or 0. for p in phases) if budgets_ok else None
    total = known if budgets_ok and all(p['score'] is not None for p in phases) else None
    s.update(scoring_policy={'version': VERSION, 'basis': 'completed_phase_budget',
                            'stage_budgets_valid': bool(budgets_ok), 'quality_affects_score': False,
                            'event_deductions': False}, scoring_version=VERSION,
             process_score=total, known_process_score=known, completed_score=known,
             estimated_process_score=total, progress=total/100 if total is not None else None,
             progress_percent=total)
    for key in ('process_score', 'known_process_score', 'completed_score', 'estimated_process_score'):
        s[key+'_before_penalties'] = s[key]
    for key in list(s):
        if key == 'dual_scoring' or key.startswith(('official_F', 'official_B', 'process_F', 'process_B')):
            s.pop(key, None)
    return s

def enrich(s, source='current_scorer'):
    if not s.get('phases'):
        return s
    aggregate(s)
    s['scoring_policy']['source'] = source
    valid = s.get('execution_valid', s.get('valid')) is True and s.get('valid') is not False
    ended = s.get('lifecycle') not in ('running', 'not_started')
    status = s.get('status')
    success = (status in ('success', 'success_pending_quality') and valid and
               s.get('terminal') is True and s.get('constraints_ok') is True and
               s.get('terminated') is False and all(p.get('complete') is True for p in s['phases']))
    if success and ended and s['process_score'] is not None:
        s.update(status='success', status_text='成功', success=True,
                 message='所有阶段、终态及约束通过；按已完成阶段的满分相加。')
    s['official_score'] = s['process_score'] if valid and (status == 'failed' or (success and ended)) else None
    if 'formal_score' in s:
        s['formal_score'] = s['official_score']
    s['official_score_before_penalties'] = s['official_score']
    events = (s.get('recoverable_penalty') or {}).get('events', s.get('recoverable_events', []))
    s['recoverable_penalty'] = dict(policy_version=VERSION, event_count=len(events), events=events,
                                   points_per_event=0, total_deduction=0, applied_deduction=0,
                                   score_before=s['process_score'], score_after=s['process_score'],
                                   scope='diagnostic_only')
    if status == 'failed':
        s['message'] = '任务判定失败；正式成绩取末次过程分，即已完成阶段满分之和。'
    return s
