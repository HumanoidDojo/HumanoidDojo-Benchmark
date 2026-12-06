"""Pure scoring state machine for the current versioned scoring atlas.

Physical predicates belong to the observer.  This module never changes a scene,
imports MuJoCo/SONIC/DDS. Stage completion is historical; retained object
relations must also pass the current terminal predicate. Motion quality is
supplied by the versioned measurement engine or an independent human review.
"""
from g1_scoring_copy import copy_evidence as deepcopy
import hashlib
import json
import math
from pathlib import Path
from g1_equal_quality import VERSION as EQUAL_QUALITY_VERSION, policy as equal_quality_policy
from g1_equal_quality import automatic_update as equal_automatic_update, manual_update as equal_manual_update, aggregate as equal_aggregate


CONFIG_DIR = Path(__file__).resolve().parent / 'configs'
# Keep older rubric files available to running scorers and captured replays.
RUBRIC_PATH = CONFIG_DIR / 'g1_task_scoring_rubric_20261201_unified_equal_weights.json'
# Preserve the previous threshold file for sealed captures and running scorers.
THRESHOLDS_PATH = CONFIG_DIR / 'g1_task_scoring_thresholds_20261201_unified_equal_weights.json'
# Keep the v1 file unchanged: an already-running v1 scorer reloads it on reset.
PENALTY_PATH = CONFIG_DIR / 'g1_task_scoring_regrasp_policy.json'
PENALTY_VERSION = 'regrasp-repickup-only-v2'
LEGACY_PENALTY_VERSION = 'recoverable-5-per-occurrence-v1'
RECOVERABLE_EVENT_CODES = ('regrasp', 'repickup')
POINTS_PER_RECOVERABLE_EVENT = 5.
SOURCE_RUBRIC_SHA256 = '75663c503332795a8f341b0c9b6d155e417487d51aa34a8094dfe81b551def84'
SCHEMA_VERSION = 'g1-task-scoring-v1'
FINISH_REASONS = {
    'terminal_pending_review': '最终目标已达标，已停止执行；中间阶段记录待复核',
    'completed': '所有必需阶段、终态和约束已通过',
    'timeout': '到达本回合截止时限',
    'control_step_limit': '达到本回合控制步数上限',
    'manual_reset': '操作者重置回合',
    'user_stop': '操作者结束回合',
    'system_error': '系统异常，需核查本回合有效性',
    'fatal_event': '触发终止失败事件',
    'terminated': '触发终止失败事件',
    'no_execution': '本回合未执行机器人动作，不参与任务成绩统计',
}
STATUS_TEXT = {
    'unassessed': '未评测', 'running': '评测中', 'failed': '失败',
    'invalid': '无效／不可测', 'unmeasurable': '缺少必需测量',
    'record_review': '记录待核对', 'pending_judgement': '待补判定',
    'pending_phases': '待补阶段', 'success_pending_quality': '成功 · 待评分',
    'success': '成功',
}
# Legacy snapshot review only; new snapshots use g1_equal_quality.
FLUENCY_WEIGHTS = {'smoothness': .4, 'continuity': .25,
                   'pathEconomy': .2, 'timeEfficiency': .15}
STABILITY_WEIGHTS = {'balance': .4, 'objectRelation': .35, 'contact': .25}
QUALITY_GROUPS = {'fluency': FLUENCY_WEIGHTS, 'stability': STABILITY_WEIGHTS}
QUALITY_KEYS = tuple(FLUENCY_WEIGHTS) + tuple(STABILITY_WEIGHTS)


def _automatic_quality_update(phase, values, mode):
    """Aggregate measured components; only declared fixed NA can remove weight.

    ``applied_na`` and its configuration hash are emitted by the trusted engine
    from its fixed task/phase configuration, never inferred from absent data.
    The teleop policy overrides NA for path/time and preserves their weights.
    """
    if phase.get('quality_policy_version') == EQUAL_QUALITY_VERSION:
        return equal_automatic_update(phase, values, mode)
    if not isinstance(values, dict):
        raise ValueError('Automatic phase quality must be an object')
    source = deepcopy(values.get('quality_source') or {})
    if not isinstance(source, dict):
        raise ValueError('quality_source must be an object')
    source.setdefault('kind', 'automatic_candidate')
    source['mode'] = mode
    declared = source.get('applied_na', [])
    if not isinstance(declared, list) or set(declared) - set(QUALITY_KEYS):
        raise ValueError('applied_na must list known fixed configuration components')
    if declared and not source.get('config_sha256'):
        raise ValueError('Fixed NA declarations require a quality configuration hash')
    components = values.get('components', {})
    if not isinstance(components, dict):
        raise ValueError('Automatic quality components must be an object')
    if set(components) - set(QUALITY_GROUPS):
        raise ValueError('Unknown automatic quality component group')
    supplied_details = values.get('metric_details', {})
    if not isinstance(supplied_details, dict) or set(supplied_details) - set(QUALITY_KEYS):
        raise ValueError('Unknown automatic quality metric details')
    normalized, details, aggregation = {}, {}, {}
    excluded = []
    for group, weights in QUALITY_GROUPS.items():
        supplied = components.get(group, {})
        if not isinstance(supplied, dict) or set(supplied) - set(weights):
            raise ValueError(f'Unknown {group} quality components')
        normalized[group] = {}
        active, missing = {}, []
        for key, weight in weights.items():
            detail = deepcopy(supplied_details.get(key, {}))
            if not isinstance(detail, dict):
                raise ValueError('Each quality metric detail must be an object')
            value = _quality_number(supplied.get(key, detail.get('value')), key)
            status = detail.get('status', 'measured' if value is not None else 'not_measured')
            if status not in ('measured', 'not_measured', 'not_applicable', 'fixed'):
                raise ValueError(f'Unknown quality status: {status}')
            if mode == 'teleop' and key in ('pathEconomy', 'timeEfficiency'):
                value, status = 100., 'fixed'
                detail.update(reason='遥操作数采政策固定满分，保留原权重；不代表参考轨迹比较结果',
                              policy='teleop_fixed_100', measured=False)
            elif status == 'not_applicable' and key in declared:
                value = None
                excluded.append(key)
            elif status in ('not_measured', 'not_applicable') or value is None:
                value = None
                if status == 'not_applicable':
                    detail['reason'] = '未在固定配置声明不适用；按缺测保留，不能移除权重'
                status = 'not_measured'
            detail.update(value=value, status=status)
            detail.setdefault('reason', '固定配置声明不适用' if status == 'not_applicable'
                              else '已测量' if status == 'measured' else '缺少测量')
            detail.setdefault('penalties', [])
            normalized[group][key], details[key] = value, detail
            if status != 'not_applicable':
                active[key] = weight
                if value is None:
                    missing.append(key)
        denominator = sum(active.values())
        phase['F' if group == 'fluency' else 'B'] = (
            sum(weight * normalized[group][key] for key, weight in active.items()) / denominator
            if denominator and not missing else None)
        aggregation[group] = {'original_weights': dict(weights),
            'effective_weights': {key: weight / denominator for key, weight in active.items()} if denominator else {},
            'excluded_na': [key for key in weights if key in excluded],
            'missing': missing, 'status': 'not_measured' if missing else 'measured' if denominator else 'not_applicable'}
    source['applied_na'] = excluded
    source['na_policy'] = 'fixed_declared_only_renormalize_within_group'
    phase.update(components=normalized, metric_details=details,
                 quality_source=source, quality_aggregation=aggregation)
    phase['automatic_quality'] = deepcopy({key: phase[key] for key in
        ('F', 'B', 'components', 'metric_details', 'quality_source', 'quality_aggregation')})


def _json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode('utf-8')


def load_rubric(path=None):
    """Load the unmodified source JSON; the bundled copy has a pinned hash."""
    raw = Path(path or RUBRIC_PATH).read_bytes()
    if path is None and hashlib.sha256(raw).hexdigest() != SOURCE_RUBRIC_SHA256:
        raise ValueError('Bundled scoring rubric differs from the supplied atlas')
    return json.loads(raw)


def load_thresholds(path=None, *, task_id=None):
    """Return candidate configuration, including its calibration warning."""
    config = json.loads(Path(path or THRESHOLDS_PATH).read_text(encoding='utf-8'))
    override = config.get('task_overrides', {}).get(task_id)
    if override:
        config['values'] = {**config['values'], **override['values']}
        config['applied_task_override'] = {'task_id': task_id, **deepcopy(override)}
    return config


def load_penalty_policy():
    """The additional five-point rule is a user policy, not an atlas formula."""
    raw = PENALTY_PATH.read_bytes()
    policy = json.loads(raw)
    if (policy.get('schema_version') != 1 or policy.get('policy_version') != PENALTY_VERSION
            or policy.get('points_per_event') != POINTS_PER_RECOVERABLE_EVENT
            or policy.get('scope') != 'aggregate_once'
            or policy.get('allowed_event_codes') != list(RECOVERABLE_EVENT_CODES)):
        raise ValueError('Unsupported recoverable-event deduction policy')
    policy['sha256'] = hashlib.sha256(raw).hexdigest()
    return policy


def _snapshot_penalty_policy(snapshot):
    """Resolve sealed policy evidence without loading today's configuration.

    Legacy v1 accepted other recoverable codes. Never apply the v2 whitelist to
    those historical ledgers, or relabel their review as a new-policy execution.
    Pre-ledger snapshots retain the legacy empty-ledger behavior.
    """
    policy = snapshot.get('recoverable_penalty_policy')
    summary = snapshot.get('recoverable_penalty') or {}
    if policy is not None and not isinstance(policy, dict):
        raise ValueError('recoverable_penalty_policy must be an object')
    if not isinstance(summary, dict):
        raise ValueError('recoverable_penalty must be an object')
    version = (policy.get('policy_version') if policy is not None else
               summary.get('policy_version', LEGACY_PENALTY_VERSION))
    if version not in (LEGACY_PENALTY_VERSION, PENALTY_VERSION):
        raise ValueError(f'Unsupported recorded recoverable-event policy: {version}')
    if policy is not None and (policy.get('schema_version') != 1
            or policy.get('points_per_event') != POINTS_PER_RECOVERABLE_EVENT
            or policy.get('scope') != 'aggregate_once'):
        raise ValueError('Invalid recorded recoverable-event policy')
    if version == PENALTY_VERSION:
        if policy is None or policy.get('allowed_event_codes') != list(RECOVERABLE_EVENT_CODES):
            raise ValueError('The v2 policy requires the fixed regrasp/repickup whitelist')
        allowed = RECOVERABLE_EVENT_CODES
    else:
        allowed = None
    return version, allowed


def _recoverable_ledger(snapshot):
    """Older snapshots have an empty ledger; existing ledgers must be intact."""
    _, allowed = _snapshot_penalty_policy(snapshot)
    events = snapshot.setdefault('recoverable_events', [])
    if not isinstance(events, list):
        raise ValueError('recoverable_events must be a list')
    ids = set()
    for index, event in enumerate(events, 1):
        if (not isinstance(event, dict) or not isinstance(event.get('event_id'), str)
                or not event['event_id'] or event['event_id'] in ids
                or event.get('occurrence_index') != index
                or event.get('penalty_points') != POINTS_PER_RECOVERABLE_EVENT):
            raise ValueError('Invalid automatic recoverable-event ledger')
        ids.add(event['event_id'])
        if allowed is not None and event.get('code') not in allowed:
            raise ValueError('Recorded event is outside its v2 deduction policy')
    digest = hashlib.sha256(_json_bytes(events)).hexdigest()
    if snapshot.get('recoverable_ledger_sha256', digest) != digest:
        raise ValueError('Automatic recoverable-event ledger changed')
    snapshot['recoverable_ledger_sha256'] = digest
    return events


def _append_recoverable_events(state, events):
    """One physical occurrence has one stable ID across samples/hands/phases.

    The producer detects recovery/rearm. Repeated active-condition heartbeats
    retain the same ID and cannot alter or remove the first recorded evidence.
    """
    if not isinstance(events, list):
        raise ValueError('recoverable_events must be a list')
    ledger = _recoverable_ledger(state)
    _, allowed = _snapshot_penalty_policy(state)
    ids = {event['event_id'] for event in ledger}
    phases = {phase['id'] for phase in state['phases']}
    for supplied in events:
        if not isinstance(supplied, dict):
            raise ValueError('Each recoverable event must be an object')
        event_id = supplied.get('event_id')
        if not isinstance(event_id, str) or not event_id.strip() or len(event_id) > 512:
            raise ValueError('A recoverable event requires a stable nonempty event_id')
        if event_id in ids:
            continue
        event = deepcopy(supplied)
        if not isinstance(event.get('code'), str) or not event['code'].strip():
            raise ValueError('A recoverable event requires a nonempty code')
        event['sim_time'] = _number(event.get('sim_time', state['sim_time']), 'recoverable_event.sim_time')
        if event.get('phase_id') is not None and event['phase_id'] not in phases:
            raise ValueError('Recoverable event names an unknown task phase')
        if 'phase_ids' in event and (not isinstance(event['phase_ids'], list)
                or any(phase not in phases for phase in event['phase_ids'])):
            raise ValueError('recoverable_event.phase_ids must name known task phases')
        event.setdefault('message', event.get('reason') or event['code'])
        event.setdefault('reason', event['message'])
        event.setdefault('evidence', {})
        # Non-whitelisted diagnostics do not charge or consume an event ID.
        # Validate the producer's finite JSON protocol even when not charging.
        _json_bytes(event)
        if allowed is not None and event['code'] not in allowed:
            continue
        event.update(event_id=event_id, occurrence_index=len(ledger) + 1,
                     penalty_points=POINTS_PER_RECOVERABLE_EVENT)
        # A stable portable record is required for snapshot/review integrity.
        _json_bytes(event)
        ledger.append(event)
        ids.add(event_id)
    state['recoverable_ledger_sha256'] = hashlib.sha256(_json_bytes(ledger)).hexdigest()


def _deduct_recoverable(score, deduction):
    return max(0., min(100., score - deduction)) if score is not None else None


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a finite number')
    if not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    return float(value)


def _quality_number(value, name):
    if value is None:
        return None
    value = _number(value, name)
    if not 0 <= value <= 100:
        raise ValueError(f'{name} must be between 0 and 100')
    return value


def _flag(value, name):
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    raise ValueError(f'{name} must be true, false, or null')


def _quality_update(phase, values, source):
    if phase.get('quality_policy_version') == EQUAL_QUALITY_VERSION:
        return equal_manual_update(phase, values, source)
    if not isinstance(values, dict):
        raise ValueError('Phase quality must be an object')
    components = values.get('components')
    if components is not None:
        if not isinstance(components, dict):
            raise ValueError('components must be an object')
        validated = {}
        for group, weights in (('fluency', FLUENCY_WEIGHTS),
                               ('stability', STABILITY_WEIGHTS)):
            if group not in components:
                continue
            supplied = components[group]
            if not isinstance(supplied, dict) or set(supplied) - set(weights):
                raise ValueError(f'Unknown {group} quality components')
            validated[group] = {
                key: _quality_number(supplied.get(key), f'{group}.{key}')
                for key in weights}
            # Missing components stay unknown; no renormalisation or full-score
            # default is allowed by the atlas.
            value = (sum(weights[key] * validated[group][key] for key in weights)
                     if all(v is not None for v in validated[group].values())
                     else None)
            phase['F' if group == 'fluency' else 'B'] = value
        if set(components) - {'fluency', 'stability'}:
            raise ValueError('Unknown quality component group')
        phase.setdefault('components', {}).update(validated)
    for key, alias in (('F', 'f'), ('B', 'b')):
        if key in values or alias in values:
            phase[key] = _quality_number(values.get(key, values.get(alias)), key)
    phase['quality_source'] = deepcopy(source)


def _required_unavailable(snapshot):
    return [item for item in snapshot.get('unavailable', [])
            if not isinstance(item, dict) or item.get('required', True)]


def _refresh(snapshot):
    """Apply atlas index.html assessTask precedence, plus live lifecycle."""
    phases = snapshot['phases']
    for phase in phases:
        complete, f, b = phase['complete'], phase['F'], phase['B']
        if snapshot.get('quality_policy', {}).get('version') == EQUAL_QUALITY_VERSION:
            equal_aggregate(phase)
            quality = phase['quality']
        else:
            groups = phase.get('quality_aggregation', {})
            automatic = phase.get('quality_source', {}) or {}
            active_groups = {'F': .4, 'B': .6}
            if automatic.get('kind', '').startswith('automatic'):
                for key, group in (('F', 'fluency'), ('B', 'stability')):
                    if groups.get(group, {}).get('status') == 'not_applicable':
                        active_groups.pop(key)
            denominator = sum(active_groups.values())
            quality = (sum(weight * phase[key] for key, weight in active_groups.items()) / denominator
                       if denominator and all(phase[key] is not None for key in active_groups) else None)
            phase['quality_weights'] = {key: weight / denominator for key, weight in active_groups.items()} if denominator else {}
            phase['quality'] = quality
        phase['estimated_score'] = phase['budget'] * quality / 100 if quality is not None else None
        phase['score'] = (0.0 if complete is False else
                          phase['budget'] * quality / 100
                          if complete is True and quality is not None else None)
    complete_c = all(p['complete'] is not None for p in phases)
    progress = (sum(p['weight'] * bool(p['complete']) for p in phases)
                if complete_c else None)
    process = (sum(p['score'] for p in phases)
               if all(p['score'] is not None for p in phases) else None)
    events = _recoverable_ledger(snapshot)
    deduction = len(events) * POINTS_PER_RECOVERABLE_EVENT
    snapshot['process_score_before_penalties'] = process
    process = _deduct_recoverable(process, deduction)
    snapshot['progress'] = progress
    snapshot['progress_percent'] = progress * 100 if progress is not None else None
    snapshot['process_score'] = process
    snapshot['known_process_score_before_penalties'] = sum(p['score'] or 0 for p in phases)
    snapshot['known_process_score'] = _deduct_recoverable(snapshot['known_process_score_before_penalties'], deduction)
    snapshot['completed_score_before_penalties'] = (sum(p['score'] for p in phases if p['complete'] is True)
        if all(p['score'] is not None for p in phases if p['complete'] is True) else None)
    snapshot['completed_score'] = _deduct_recoverable(snapshot['completed_score_before_penalties'], deduction)
    snapshot['estimated_process_score_before_penalties'] = (sum(p['estimated_score'] for p in phases)
        if all(p['estimated_score'] is not None for p in phases) else None)
    snapshot['estimated_process_score'] = _deduct_recoverable(snapshot['estimated_process_score_before_penalties'], deduction)
    snapshot['official_score'] = None
    snapshot['valid'] = snapshot['execution_valid']
    snapshot['success'] = False
    snapshot['ready_to_finish'] = False
    invalid = snapshot['execution_valid'] is False
    failure = snapshot['terminated'] is True or snapshot['constraints_ok'] is False
    missing = _required_unavailable(snapshot)
    if invalid:
        state, message = 'invalid', '正式成绩不计入统计；过程证据与人工评分仅供核查。'
    elif snapshot['lifecycle'] == 'not_started':
        state, message = 'unassessed', '尚未开始评测。'
    elif failure:
        state, message = 'failed', '终止失败或约束违规已锁存，后续完成不能恢复成功。'
        if snapshot['execution_valid'] is True:
            snapshot['official_score'] = 0.0
    elif missing:
        snapshot['valid'] = None
        state, message = 'unmeasurable', '缺少必需测量；不能将不可测记录记为零分失败。'
    elif snapshot['execution_valid'] is not True:
        state, message = 'unassessed', '记录有效性未判定。'
    elif snapshot['terminal'] is False:
        state, message = 'failed', '最终目标未通过，过程分单独保留。'
        snapshot['official_score'] = 0.0
    elif snapshot['terminal'] is True and any(p['complete'] is False for p in phases):
        state, message = 'record_review', '终态达标但有必需阶段未完成，需核对记录后再发布成绩。'
    elif any(v is None for v in (snapshot['terminated'], snapshot['constraints_ok'],
                                snapshot['terminal'])):
        state, message = 'pending_judgement', '终止失败、约束合规和终态判定尚未补齐。'
    elif not complete_c:
        state, message = 'pending_phases', '每个必需阶段均需完成判定；未尝试阶段应明确记未完成。'
    elif any(p['complete'] is False for p in phases):
        state, message = 'failed', '必需阶段未全部完成。'
        snapshot['official_score'] = 0.0
    else:
        state = 'success_pending_quality' if process is None else 'success'
        message = ('完成判定通过，但F/B尚未补齐。' if process is None else
                   '所有阶段、终态及约束通过，正式成绩按完整精度计算。')
        snapshot['official_score'] = process
        snapshot['success'] = True
        snapshot['ready_to_finish'] = True
    snapshot['provisional_status'] = state
    if snapshot['lifecycle'] == 'running' and state not in ('failed', 'invalid', 'unmeasurable'):
        state, message = 'running', '正在评测；当前阶段完成与终态证据尚未封存。'
        snapshot['official_score'] = None
        snapshot['success'] = False
    elif snapshot['lifecycle'] == 'running' and state == 'failed' and not failure:
        # A not-yet-reached terminal predicate is normal during execution.
        state, message = 'running', '正在评测；最终目标尚未通过。'
        snapshot['official_score'] = None
    snapshot['status'] = state
    snapshot['status_text'] = STATUS_TEXT[state]
    snapshot['message'] = message
    snapshot['official_score_before_penalties'] = (snapshot['process_score_before_penalties']
        if snapshot['official_score'] is not None and snapshot['success'] else snapshot['official_score'])
    before = snapshot['process_score_before_penalties']
    policy_version, allowed = _snapshot_penalty_policy(snapshot)
    snapshot['recoverable_penalty'] = {
        'policy_version': policy_version, 'event_count': len(events),
        'points_per_event': POINTS_PER_RECOVERABLE_EVENT, 'total_deduction': deduction,
        'applied_deduction': before - process if before is not None else None,
        'score_before': before, 'score_after': process, 'scope': 'aggregate_once',
        'events': events,
    }
    if allowed is not None:
        snapshot['recoverable_penalty']['allowed_event_codes'] = list(allowed)
    if snapshot['started_sim_time'] is not None and snapshot['sim_time'] is not None:
        snapshot['elapsed_s'] = snapshot['sim_time'] - snapshot['started_sim_time']
    snapshot['record'] = {
        'valid': snapshot['valid'], 'terminated': snapshot['terminated'],
        'compliant': snapshot['constraints_ok'], 'goal': snapshot['terminal'],
        'phases': {p['id']: {'c': p['complete'], 'f': p['F'], 'b': p['B']}
                   for p in phases}}
    return snapshot


class TaskScorer:
    """Score one execution; use a new object for every reset/episode.

    ``update`` accepts observer dictionaries with sim_time, phases, terminal,
    constraints_ok, fatal_events, recoverable_events, metrics, and unavailable. True phase
    completion latches; terminal is rechecked on every observation.  A false
    constraint or fatal event latches failure.  ``finish`` returns the final
    snapshot; subsequent update calls leave that snapshot unchanged.
    """

    def __init__(self, task_id, mode='teleop', thresholds=None):
        if mode not in ('teleop', 'autonomous'):
            raise ValueError('mode must be teleop or autonomous')
        rubric = load_rubric()
        task = next((t for t in rubric['tasks'] if t['id'] == task_id), None)
        if task is None:
            raise ValueError(f'Unknown task id: {task_id}')
        if thresholds is None:
            thresholds = load_thresholds(task_id=task_id)
        elif isinstance(thresholds, (str, Path)):
            thresholds = load_thresholds(thresholds, task_id=task_id)
        if not isinstance(thresholds, dict):
            raise ValueError('thresholds must be a config dictionary or JSON path')
        thresholds = deepcopy(thresholds)
        if 'values' not in thresholds:
            thresholds = {'version': 'custom-unvalidated', 'status': 'candidate_unvalidated',
                          'calibrated': False, 'values': thresholds}
        thresholds.setdefault('status', 'candidate_unvalidated')
        thresholds.setdefault('calibrated', False)
        thresholds.pop('sha256', None)
        thresholds['sha256'] = hashlib.sha256(_json_bytes(thresholds)).hexdigest()
        self.task_id, self.mode = task_id, mode
        self.task = deepcopy(task)
        self._state = {
            'schema_version': SCHEMA_VERSION, 'task_id': task_id,
            'task_name': task['name'], 'domain': task['domain'],
            'difficulty': task['difficulty'], 'mode': mode,
            'rubric_version': rubric['version'], 'rubric_sha256': SOURCE_RUBRIC_SHA256,
            'rubric_source': str(RUBRIC_PATH.relative_to(CONFIG_DIR.parent)),
            'thresholds': thresholds, 'terminal_rule': task['terminal'],
            'constraints': deepcopy(task['constraints']),
            'order_note': task['orderNote'], 'source_note': task['sourceNote'],
            'lifecycle': 'not_started', 'started_sim_time': None, 'sim_time': None,
            'time_available': None,
            'finished_sim_time': None, 'elapsed_s': None, 'finish_reason': None,
            'finish_reason_text': None, 'execution_valid': None,
            'terminated': None, 'constraints_ok': None, 'terminal': None,
            'fatal_events': [], 'unavailable': [], 'metrics': {}, 'system_error': None,
            'recoverable_events': [], 'recoverable_penalty_policy': load_penalty_policy(),
            'review_history': [],
            'quality_policy': equal_quality_policy(mode),
            'phases': [{
                'id': p['id'], 'name': p['name'], 'budget': p['max'],
                'weight': p['weight'], 'd': p['d'], 'k': p['k'],
                'completion_rule': p['completion'], 'failure_rule': p['failure'],
                'complete': None, 'F': None, 'B': None, 'components': {},
                'quality_policy_version': EQUAL_QUALITY_VERSION,
                'quality_source': None, 'evidence': {}, 'completion_evidence': None,
                'completed_sim_time': None, 'reason': '尚未观测',
            } for p in task['phases']],
        }
        if task.get('scoring_condition_version'):
            self._state.update(scoring_condition_version=task['scoring_condition_version'],
                               task_object_bindings=deepcopy(task['objects']),
                               failure_rule=task.get('failure_rule'))
        _refresh(self._state)

    def start(self, sim_time):
        if self._state['lifecycle'] != 'not_started':
            raise ValueError('A TaskScorer can only start once; create one per episode')
        sim_time = _number(sim_time, 'sim_time')
        self._state.update(lifecycle='running', started_sim_time=sim_time,
                           sim_time=sim_time, time_available=True,
                           execution_valid=True, terminated=False)
        return self.snapshot()

    def update(self, observation):
        if self._state['lifecycle'] == 'finished':
            return self.snapshot()
        if self._state['lifecycle'] != 'running':
            raise ValueError('Call start(sim_time) before update')
        if not isinstance(observation, dict):
            raise ValueError('observation must be an object')
        state = deepcopy(self._state)
        valid = _flag(observation['valid'], 'valid') if 'valid' in observation else None
        raw_time = observation.get('sim_time', state['sim_time'])
        state['time_available'] = True
        try:
            time = _number(raw_time, 'sim_time')
        except ValueError:
            if valid is not False:
                raise
            time = state['sim_time']
            state['time_available'] = False
            state['invalid_observed_time'] = repr(raw_time)
        if time < state['sim_time']:
            if valid is not False:
                raise ValueError('sim_time must not go backwards within one episode')
            state['time_available'] = False
            state['invalid_observed_time'] = repr(raw_time)
            time = state['sim_time']
        state['sim_time'] = time
        if 'valid' in observation:
            # A confirmed system/measurement invalidity cannot be repaired by
            # a later normal frame. Unknown availability uses unavailable[].
            if valid is False:
                state['execution_valid'] = False
            elif valid is True and state['execution_valid'] is not False:
                state['execution_valid'] = True
        supplied = observation.get('phases', {})
        if not isinstance(supplied, dict):
            raise ValueError('phases must map phase ids to observations')
        known = {p['id']: p for p in state['phases']}
        quality_by_phase = observation.get('phase_quality', {})
        if not isinstance(quality_by_phase, dict) or set(quality_by_phase) - set(known):
            raise ValueError('phase_quality must map known phase ids to quality packages')
        if set(supplied) - set(known):
            raise ValueError(f'Unknown phase ids: {sorted(set(supplied) - set(known))}')
        for phase_id, values in supplied.items():
            if not isinstance(values, dict):
                raise ValueError('Each phase observation must be an object')
            phase = known[phase_id]
            complete = _flag(values.get('complete'), f'{phase_id}.complete')
            if phase['complete'] is not True and complete is not None:
                phase['complete'] = complete
                if complete:
                    phase['completed_sim_time'] = time
                    phase['completion_evidence'] = deepcopy(values.get('evidence', {}))
            if 'evidence' in values:
                phase['evidence'] = deepcopy(values['evidence'])
            phase['reason'] = values.get('reason',
                                        '已观测到阶段完成' if phase['complete'] else
                                        phase['failure_rule'])
            for key in ('available', 'current', 'hold_s', 'hold_required_s'):
                if key in values:
                    phase[key] = deepcopy(values[key])
            if 'quality' in values:
                _automatic_quality_update(phase, values['quality'], self.mode)
        for phase_id, quality in quality_by_phase.items():
            _automatic_quality_update(known[phase_id], quality, self.mode)
        if 'recoverable_events' in observation:
            _append_recoverable_events(state, observation['recoverable_events'])
        if 'terminal' in observation:
            state['terminal'] = _flag(observation['terminal'], 'terminal')
        events = observation.get('fatal_events', [])
        if not isinstance(events, list):
            raise ValueError('fatal_events must be a list')
        if 'constraints_ok' in observation:
            compliant = _flag(observation['constraints_ok'], 'constraints_ok')
            if state['constraints_ok'] is not False:
                state['constraints_ok'] = compliant
            if compliant is False:
                state['terminated'] = True
                # The observer's ordered events contain the actual action and
                # its evidence. A generic gate must not hide that first cause.
                if not events:
                    self._add_event(state, {'code': 'constraint_violation',
                        'message': '已确认违反任务必需操作约束',
                        'evidence': observation.get('constraint_evidence', {})})
        for event in events:
            self._add_event(state, event)
            state['terminated'] = True
        if 'unavailable' in observation:
            if not isinstance(observation['unavailable'], list):
                raise ValueError('unavailable must be a list')
            state['unavailable'] = deepcopy(observation['unavailable'])
        for key in ('metrics', 'terminal_available', 'terminal_evidence', 'terminal_reason',
                    'system_error', 'motion_quality', 'quality_trace', 'quality_reference'):
            if key in observation:
                state[key] = deepcopy(observation[key])
        self._state = state
        return self.snapshot()

    @staticmethod
    def _add_event(state, event):
        if not isinstance(event, dict) or not event.get('code'):
            raise ValueError('Each fatal event must have a nonempty code')
        event = deepcopy(event)
        event.setdefault('message', str(event['code']))
        event.setdefault('evidence', {})
        event.setdefault('sim_time', state['sim_time'])
        if not any(e['code'] == event['code'] and e['message'] == event['message']
                   for e in state['fatal_events']):
            state['fatal_events'].append(event)

    def set_quality(self, phase_id, F=None, B=None, components=None,
                    reviewer=None, note=None):
        """Set human quality (including after finish); never infer it from motion."""
        values = {'F': F, 'B': B}
        if components is not None:
            # Components derive the provided group(s). Explicit numeric F/B may
            # override them; the default None must not erase a derived group.
            values = {'components': components}
            if F is not None:
                values['F'] = F
            if B is not None:
                values['B'] = B
        state = deepcopy(self._state)
        phase = next((p for p in state['phases'] if p['id'] == phase_id), None)
        if phase is None:
            raise ValueError(f'Unknown phase id: {phase_id}')
        _quality_update(phase, values, {'kind': 'manual', 'reviewer': reviewer, 'note': note})
        self._state = state
        return self.snapshot()

    def finish(self, reason='user_stop', invalid=False):
        """Seal observations and return a snapshot. Repeated finish is idempotent."""
        if self._state['lifecycle'] == 'finished':
            return self.snapshot()
        if not isinstance(reason, str) or not reason:
            raise ValueError('finish reason must be a nonempty string')
        if not isinstance(invalid, bool):
            raise ValueError('invalid must be a boolean')
        self._state.update(lifecycle='finished', finish_reason=reason,
                           finish_reason_text=FINISH_REASONS.get(reason, reason),
                           finished_sim_time=self._state['sim_time'])
        if invalid:
            self._state['execution_valid'] = False
        elif (reason in ('timeout', 'control_step_limit') and self._state['execution_valid'] is True
              and not _required_unavailable(self._state)):
            self._add_event(self._state, {'code': reason, 'message': FINISH_REASONS[reason]})
            self._state['terminated'] = True
        return self.snapshot()

    def snapshot(self):
        return deepcopy(_refresh(self._state))


def apply_review(snapshot, review):
    """Return an independently reviewed copy; never mutate automatic evidence.

    Review schema: {reviewer, note, phases: {phase_id: {F, B, components,
    complete, evidence}}, valid?, terminal?, constraints_ok?}. A human may mark
    an execution invalid or correct stage/terminal annotations. Confirmed fatal
    events and hard constraint failures cannot be erased by a review. Required
    unavailable mechanisms remain unmeasurable. No missing quality is filled.
    """
    if not isinstance(snapshot, dict) or snapshot.get('schema_version') != SCHEMA_VERSION:
        raise ValueError('Unsupported task scoring snapshot')
    if not isinstance(review, dict):
        raise ValueError('review must be an object')
    protected = {'recoverable_events', 'recoverable_penalty', 'recoverable_penalty_policy',
                 'recoverable_ledger_sha256'}
    if protected & set(review):
        raise ValueError('A review cannot replace or erase automatic recoverable-event deductions')
    result = deepcopy(snapshot)
    _recoverable_ledger(result)
    automatic = result.get('automatic_record')
    if automatic is not None:
        if (result['recoverable_events'] != automatic.get('recoverable_events', [])
                or result.get('recoverable_penalty_policy') != automatic.get('recoverable_penalty_policy')):
            raise ValueError('A review cannot change the original automatic recoverable-event ledger')
    if 'automatic_record' not in result:
        result['automatic_record'] = deepcopy({key: value for key, value in snapshot.items()
            if key not in ('review_history', 'review_applied', 'automatic_record')})
    if review.get('task_id', result['task_id']) != result['task_id']:
        raise ValueError('Review task_id does not match snapshot')
    if ('episode_id' in review and 'episode_id' in result and
            review['episode_id'] != result['episode_id']):
        raise ValueError('Review episode_id does not match snapshot')
    phases = review.get('phases', {})
    if not isinstance(phases, dict):
        raise ValueError('review.phases must map phase ids to review objects')
    known = {p['id']: p for p in result['phases']}
    if set(phases) - set(known):
        raise ValueError(f'Unknown phase ids: {sorted(set(phases) - set(known))}')
    source = {'kind': 'manual_review', 'reviewer': review.get('reviewer'),
              'note': review.get('note')}
    for phase_id, values in phases.items():
        if not isinstance(values, dict):
            raise ValueError('Each phase review must be an object')
        phase = known[phase_id]
        if 'complete' in values or 'c' in values:
            phase['complete'] = _flag(values.get('complete', values.get('c')), 'complete')
            phase['completion_review'] = deepcopy(source)
        if 'evidence' in values:
            # Keep the original automatic evidence intact and identifiable.
            phase['review_evidence'] = deepcopy(values['evidence'])
        if any(key in values for key in ('F', 'B', 'f', 'b', 'components')):
            _quality_update(phase, values, source)
    if 'valid' in review:
        result['execution_valid'] = _flag(review['valid'], 'valid')
    if 'terminal' in review:
        result['terminal'] = _flag(review['terminal'], 'terminal')
    if 'constraints_ok' in review:
        compliant = _flag(review['constraints_ok'], 'constraints_ok')
        if result['constraints_ok'] is False and compliant is not False:
            raise ValueError('A review cannot erase a confirmed constraint violation')
        result['constraints_ok'] = compliant
        if compliant is False:
            result['terminated'] = True
    if 'terminated' in review:
        terminated = _flag(review['terminated'], 'terminated')
        if result['terminated'] is True and terminated is not True:
            raise ValueError('A review cannot erase a latched terminal failure')
        result['terminated'] = terminated
    result['review_history'].append(deepcopy(review))
    result['review_applied'] = True
    return deepcopy(_refresh(result))


def apply_quality(snapshot, qualities, reviewer=None, note=None):
    """Convenience wrapper for a quality-only offline review."""
    return apply_review(snapshot, {'phases': qualities, 'reviewer': reviewer, 'note': note})
