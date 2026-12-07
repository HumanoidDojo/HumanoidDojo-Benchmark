"""Apply a frozen demonstration baseline to measured phase path/time values.

Offline use preserves every other measured component and all physics outcomes.
This is also a small auditable counterpart of the online ratio calculation.
"""
from copy import deepcopy
import math

from g1_motion_quality import ENGINE_SHA256, GROUPS, QUALITY_KEYS, _bounded_bad


def compare_dataset_efficiency(quality, references, config):
    result = deepcopy(quality)
    task = result['task_id']
    bank = [ref for ref in references if ref.get('task_id') == task
            and ref.get('policy') == 'dataset_trajectories' and ref.get('eligible')]
    if len(bank) != 1:
        raise ValueError(f'Expected one frozen dataset baseline for {task}, got {len(bank)}')
    ref = bank[0]
    if ref.get('config_sha256') != config['config_sha256'] or ref.get('engine_sha256') != ENGINE_SHA256:
        raise ValueError('Dataset baseline must use the current configuration and comparison engine')
    for pid, phase in result['phase_quality'].items():
        stats = phase['phase_stats']
        baseline = ref['phases'].get(pid)
        if baseline is None:
            continue
        selection = dict(policy='dataset_trajectories', reference_sha256=ref['reference_sha256'],
            source_dataset=ref['source_dataset'], phase_id=pid, aggregation=ref['aggregation'], scope=ref['scope'],
            reference_count=baseline['reference_count'], episode_indices=baseline['episode_indices'],
            initial_state_matching='task_distribution_no_pose_filter')
        for key, field, prefix, units in [('pathEconomy', 'path_m', 'path', 'm'),
                                          ('timeEfficiency', 'duration_s', 'time', 's')]:
            if key in config.get('na_by_task_phase', {}).get(task, {}).get(pid, []):
                continue
            actual, reference = stats[field], baseline[field]
            if not all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in (actual, reference)):
                raise ValueError(f'Invalid measured efficiency values: {pid}/{field}')
            if stats.get('start_sim_time') is None:
                continue
            minimum = config['reference']['minimum_path_m' if prefix == 'path' else 'minimum_duration_s']
            if reference < minimum:
                raise ValueError(f'Insufficient demonstration movement/duration: {pid}/{field}')
            ratio = actual / reference
            value = 100. * (1. - _bounded_bad(ratio, config['reference'][prefix+'_free_ratio'],
                                             config['reference'][prefix+'_zero_ratio']))
            details = dict(value=value, status='measured', reason='指定示范数据集的同任务阶段中位数基准',
                evidence=dict(actual=actual, reference=reference, ratio=ratio, units=units,
                              provisional=not stats['complete'], selection=selection, legal_hold_excluded=True),
                penalties=[] if value >= 100 else [dict(code='reference_'+prefix+'_excess',
                    value=ratio, threshold=config['reference'][prefix+'_free_ratio'], amount=100.-value,
                    phase_id=pid, sim_time=result.get('sim_time'))])
            phase['metric_details'][key] = details
            phase['components']['fluency'][key] = value
        phase['quality_source'].update(reference_sha256=ref['reference_sha256'],
            efficiency_comparison=dict(policy='dataset_trajectories', engine_sha256=ENGINE_SHA256,
                                       basis='existing sealed phase path_m/duration_s'))
    global_details = {}
    for key in QUALITY_KEYS:
        records = [p['metric_details'][key] for p in result['phase_quality'].values()
                   if p['phase_stats']['start_sim_time'] is not None or p['phase_stats']['complete']]
        values = [r['value'] for r in records if r['value'] is not None]
        missing = any(r['status'] == 'not_measured' for r in records)
        global_details[key] = dict(value=min(values) if values and not missing else None,
            status='not_measured' if missing or not values else 'measured',
            reason='conservative phase summary; scorer consumes each phase separately')
    result['metric_details'] = global_details
    result['components'] = {group: {key: global_details[key]['value'] for key in keys}
                            for group, keys in GROUPS.items()}
    result['reference_sha256'] = [ref['reference_sha256']]
    result['quality_source']['efficiency_comparison'] = dict(
        policy='dataset_trajectories', engine_sha256=ENGINE_SHA256,
        reference_sha256=ref['reference_sha256'], preserved_other_metrics=True)
    return result


def rescore_snapshot(snapshot, references, config):
    from g1_task_scoring import _automatic_quality_update, _refresh
    result = deepcopy(snapshot)
    if result.get('mode') != 'autonomous' or result.get('lifecycle') != 'finished':
        raise ValueError('Only finished autonomous attempts can be rescored')
    quality = compare_dataset_efficiency(result['motion_quality'], references, config)
    for phase in result['phases']:
        _automatic_quality_update(phase, quality['phase_quality'][phase['id']], 'autonomous')
    result['motion_quality'] = quality
    result['quality_reference']['policy'] = 'dataset_trajectories'
    result['quality_reference']['source_dataset'] = references[0]['source_dataset']
    result['quality_reference']['reference_sha256'] = quality['reference_sha256']
    result = _refresh(result)
    for key in ('terminal', 'constraints_ok', 'terminated', 'execution_valid', 'fatal_events', 'recoverable_events'):
        if result.get(key) != snapshot.get(key):
            raise AssertionError(f'Efficiency comparison altered physical outcome: {key}')
    if [p['complete'] for p in result['phases']] != [p['complete'] for p in snapshot['phases']]:
        raise AssertionError('Efficiency comparison altered phase completion')
    return result
