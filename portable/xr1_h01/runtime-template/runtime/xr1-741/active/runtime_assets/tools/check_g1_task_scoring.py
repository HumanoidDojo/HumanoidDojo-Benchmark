"""Reproduce the atlas scoring/lifecycle checks without simulator or hardware."""
import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

from g1_task_scoring import (
    RUBRIC_PATH, SOURCE_RUBRIC_SHA256, THRESHOLDS_PATH, TaskScorer, apply_quality, apply_review,
    load_rubric, load_thresholds,
)


def expect_error(callback):
    try:
        callback()
    except ValueError:
        return
    raise AssertionError('Expected ValueError')


def close(actual, expected):
    assert math.isclose(actual, expected, abs_tol=1e-10), (actual, expected)


def observation(scorer, time=1., complete=True, terminal=True, constraints=True, **extra):
    return dict(sim_time=time, phases={p['id']: {
        'complete': complete, 'evidence': {'fixture': p['id']},
        'reason': 'fixture predicate',
    } for p in scorer.task['phases']}, terminal=terminal,
        constraints_ok=constraints, **extra)


def started(task='H01', **kwargs):
    scorer = TaskScorer(task, **kwargs)
    scorer.start(0.)
    return scorer


def grade_all(scorer, f=100, b=100):
    for phase in scorer.task['phases']:
        scorer.set_quality(phase['id'], f, b, reviewer='fixture')


def run_checks():
    checks = []
    rubric = load_rubric()
    assert hashlib.sha256(RUBRIC_PATH.read_bytes()).hexdigest() == SOURCE_RUBRIC_SHA256
    baseline = load_rubric(Path(__file__).parent / 'configs/g1_task_scoring_rubric_20261114_o07_single_hand.json')
    assert len(baseline['tasks']) == 40
    assert sum(len(t['phases']) for t in baseline['tasks']) == 131
    unchanged_baseline = [t for t in baseline['tasks'] if t['id'] not in ('O08', 'O09', 'R06', 'R08', 'R09', 'R10', 'I10', 'I01', 'I02', 'I03')]
    baseline_ids = {t['id'] for t in unchanged_baseline}
    current_by_id = {t['id']: t for t in rubric['tasks']}
    assert [current_by_id[t['id']] for t in unchanged_baseline] == unchanged_baseline
    cushion = deepcopy(next(t for t in baseline['tasks'] if t['id'] == 'O08'))
    cushion.update(id='O09', difficulty='困难')
    for phase in cushion['phases']:
        phase['id'] = phase['id'].replace('O08-', 'O09-', 1)
    assert current_by_id['O09'] == cushion
    assert current_by_id['O08']['difficulty'] == '中'
    assert current_by_id['O08']['objects'] != cushion['objects']
    for previous, current in (('R06', 'R09'), ('R09', 'R06')):
        migrated = deepcopy(next(t for t in baseline['tasks'] if t['id'] == previous))
        migrated['id'] = current
        for phase in migrated['phases']:
            phase['id'] = phase['id'].replace(previous+'-', current+'-', 1)
        actual = deepcopy(current_by_id[current])
        if current == 'R06':
            # Only the explicitly revised placement descriptions may differ;
            # all phase budgets, weights and other baseline fields stay pinned.
            assert '允许篮体边缘' in actual['terminal']
            assert '至少1秒' in actual['terminal']
            assert '实际台面' in actual['terminal']
            actual['terminal'] = migrated['terminal']
            for phase, original in zip(actual['phases'], migrated['phases']):
                if phase['id'] == 'R06-03':
                    assert '允许篮体边缘' in phase['completion']
                    phase['completion'] = original['completion']
                elif phase['id'] == 'R06-04':
                    assert '实际台面' in phase['completion']
                    assert '稳定持续1秒' in phase['completion']
                    assert '仅把手挂台' in phase['failure']
                    phase['completion'] = original['completion']
                    phase['failure'] = original['failure']
        assert actual == migrated
    extension_ids = {'O08', 'R08', 'I01', 'I02', 'I03'}
    assert set(current_by_id) == baseline_ids | {'O09', 'R06', 'R09', 'R10', 'I10'} | extension_ids
    assert 'O11' not in current_by_id
    assert 'R11' not in current_by_id
    assert current_by_id['R08']['objects'] == ['R_scanner', 'R_barcode_box']
    assert len(rubric['tasks']) == 40
    assert sum(len(t['phases']) for t in rubric['tasks']) == 129
    assert all(len(current_by_id[tid]['phases']) == 3 for tid in extension_ids-{'R08'})
    assert len(current_by_id['R08']['phases']) == 1
    assert RUBRIC_PATH.name == 'g1_task_scoring_rubric_20261201_unified_equal_weights.json'
    assert THRESHOLDS_PATH.name == 'g1_task_scoring_thresholds_20261201_unified_equal_weights.json'
    r10 = current_by_id['R10']
    assert r10['objects'] == ['R10_shopping_cart', 'R20', 'R23', 'R01']
    assert len(r10['phases']) == 6
    assert 'cart_stop_observed' not in r10['constraints']
    previous = load_rubric(Path(__file__).parent / 'configs/g1_task_scoring_rubric_20261123_r06_stable_checkout.json')
    assert [t for t in rubric['tasks'] if t['id'] not in ('R10','I10','I01','I02','I03','I11','I12','I13')] == [t for t in previous['tasks'] if t['id'] not in ('R10','I10','I01','I02','I03','I11','I12','I13')]
    previous_i10 = load_rubric(Path(__file__).parent / 'configs/g1_task_scoring_rubric_20261124_i10_unload_conveyor.json')
    assert [t for t in rubric['tasks'] if t['id'] not in ('I10','I01','I02','I03','I11','I12','I13')] == [t for t in previous_i10['tasks'] if t['id'] not in ('I10','I01','I02','I03','I11','I12','I13')]
    actual_row = current_by_id['I10']
    assert '传送带' in actual_row['name'] and '码垛' in actual_row['name']
    assert 'S21_1_15' in actual_row['terminal'] and 'factory_c357' in actual_row['terminal']
    assert '10%' in actual_row['terminal'] and '稳定至少1秒' in actual_row['terminal']
    assert [p['id'] for p in actual_row['phases']] == ['I10-01', 'I10-02', 'I10-03']
    assert actual_row['constraints'] == ['bimanual_box_carry', 'no_box_handles']
    previous_thresholds = load_thresholds(Path(__file__).parent / 'configs/g1_task_scoring_thresholds_20261130_r09_kneeling.json')
    thresholds = load_thresholds()
    for key in previous_thresholds.keys() - {'version', 'description', 'rubric_version', 'quality_policy'}:
        assert thresholds[key] == previous_thresholds[key], key
    assert thresholds['rubric_version'] == rubric['version']
    assert current_by_id['I10']['objects'] == ['PALLET_upper_S21_1_15', 'S21_1_15', 'F03']
    assert len(current_by_id['I10']['phases']) == 3
    assert '传送带' in current_by_id['I10']['terminal']
    for task in rubric['tasks']:
        total = sum(p['d'] * p['k'] for p in task['phases'])
        close(sum(p['max'] for p in task['phases']), 100)
        for phase in task['phases']:
            close(phase['max'], 100 * phase['d'] * phase['k'] / total)
    checks.append('source_hash_unchanged_baseline_tasks_and_office_retail_renumber_budgets')

    # The optical event is sufficient for functional success even when its
    # instant provides no movement-quality window. Missing quality stays null.
    scan = started('R08', mode='autonomous')
    assert scan.task['phases'][0]['id'] == 'R08-01'
    close(scan.task['phases'][0]['max'], 100.)
    ready = scan.update(observation(scan))
    assert ready['ready_to_finish']
    completed = scan.finish('completed')
    assert completed['success'] is True
    assert completed['status'] == 'success_pending_quality'
    assert completed['official_score'] is None
    checks.append('r08_single_optical_event_completes_without_fabricated_quality')

    # One-phase O02 keeps the measured F/B formula and does not invent quality
    # values merely because the functional grasp has completed.
    marker = started('O02', mode='autonomous')
    assert marker.task['objects'] == ['O11'] and len(marker.task['phases']) == 1
    assert marker.task['phases'][0]['id'] == 'O02-01'
    close(marker.task['phases'][0]['max'], 100.)
    marker.update(observation(marker))
    pending = marker.finish('completed')
    assert pending['status'] == 'success_pending_quality' and pending['official_score'] is None
    components = {'fluency': {'smoothness': 72., 'continuity': 80., 'pathEconomy': 90., 'timeEfficiency': 60.},
                  'stability': {'balance': 70., 'objectRelation': 60., 'contact': 90.}}
    quality = {'components': components, 'quality_source': {'kind': 'automatic_candidate',
               'config_sha256': 'explicit-test-fixture-only', 'applied_na': []},
               'metric_details': {k: {'value': v, 'status': 'measured', 'reason': 'explicit CPU test fixture'}
                                  for group in components.values() for k, v in group.items()}}
    marker = started('O02', mode='autonomous')
    marker.update(observation(marker, phase_quality={'O02-01': quality}))
    measured = marker.finish('completed')
    assert measured['status'] == 'success'
    close(measured['official_score'], (72+80+90+60+70+60+90)/7)
    quality = deepcopy(quality)
    quality['components']['stability']['contact'] = None
    quality['metric_details']['contact'].update(value=None, status='not_measured')
    marker = started('O02', mode='autonomous')
    marker.update(observation(marker, phase_quality={'O02-01': quality}))
    close(marker.finish('completed')['official_score'], (72+80+90+60+70+60)/6)
    checks.append('o02_single_grasp_phase_full_budget_available_metrics_equal')

    scorer = TaskScorer('H01')
    snap = scorer.snapshot()
    assert snap['status'] == 'unassessed' and snap['official_score'] is None
    assert all(p['F'] is None and p['B'] is None for p in snap['phases'])
    assert snap['thresholds']['calibrated'] is False
    assert snap['thresholds']['status'] == 'candidate_unvalidated'
    assert snap['difficulty'] == '低'
    expect_error(lambda: scorer.update({}))
    checks.append('unassessed_blank_quality_candidate_metadata')

    no_execution = TaskScorer('H01').finish('no_execution', invalid=True)
    assert no_execution['status'] == 'invalid' and no_execution['official_score'] is None
    assert no_execution['finish_reason'] == 'no_execution'
    assert no_execution['started_sim_time'] is None
    assert no_execution['finish_reason_text'] == '本回合未执行机器人动作，不参与任务成绩统计'
    checks.append('no_execution_can_be_sealed_invalid_without_start')

    scorer.start(2.)
    expect_error(lambda: scorer.start(2.))
    snap = scorer.update(observation(scorer, time=3., complete=False, terminal=False))
    assert snap['status'] == 'running' and snap['official_score'] is None
    close(snap['elapsed_s'], 1.)
    scorer.update(observation(scorer, time=4.))
    snap = scorer.update(observation(scorer, time=5., complete=False, terminal=False))
    assert all(p['complete'] for p in snap['phases'])
    assert snap['terminal'] is False and not snap['ready_to_finish']
    assert all(p['completion_evidence']['fixture'] == p['id'] for p in snap['phases'])
    snap = scorer.finish('manual_reset')
    assert snap['status'] == 'failed' and snap['official_score'] == 0
    assert snap['process_score'] is None
    checks.append('historical_phase_latch_current_terminal_recheck_valid_failure_zero')

    scorer = started()
    scorer.update(observation(scorer))
    assert scorer.snapshot()['ready_to_finish']
    snap = scorer.finish('completed')
    assert snap['status'] == 'success_pending_quality' and snap['success']
    assert snap['official_score'] is None and snap['process_score'] is None
    grade_all(scorer, 80, 90)
    snap = scorer.snapshot()
    assert snap['status'] == 'success'
    close(snap['official_score'], (4*80+3*90)/7)
    close(snap['process_score'], (4*80+3*90)/7)
    close(snap['progress'], 1.)
    assert snap['finish_reason_text']
    checks.append('success_waits_for_explicit_quality_full_precision')

    for task in rubric['tasks']:
        scorer = started(task['id'], mode='autonomous')
        scorer.update(observation(scorer))
        grade_all(scorer)
        snap = scorer.finish('completed')
        assert snap['status'] == 'success'
        close(snap['official_score'], 100.)
    checks.append('all_current_tasks_can_score_100_without_rounding')

    scorer = started()
    scorer.update(observation(scorer))
    grade_all(scorer, 0, 0)
    snap = scorer.finish('completed')
    assert snap['status'] == 'success' and snap['official_score'] == 0
    assert snap['success']
    checks.append('successful_zero_quality_distinguished_from_failure')

    scorer = started()
    scorer.update(observation(scorer, terminal=False))
    grade_all(scorer, 80, 90)
    snap = scorer.finish('user_stop')
    assert snap['status'] == 'failed' and snap['official_score'] == 0
    close(snap['process_score'], (4*80+3*90)/7)
    checks.append('valid_failure_keeps_process_score')

    scorer = started()
    scorer.update(observation(scorer, complete=False, terminal=False,
                              fatal_events=[{'code': 'fall', 'message': '机器人跌倒',
                                             'evidence': {'height': .2}}]))
    snap = scorer.update(observation(scorer, time=2.))
    assert snap['status'] == 'failed' and snap['terminated']
    assert snap['official_score'] == 0 and not snap['ready_to_finish']
    snap = scorer.finish('fatal_event')
    assert snap['status'] == 'failed' and len(snap['fatal_events']) == 1
    checks.append('fatal_failure_cannot_recover_with_later_completed_frames')

    scorer = started()
    scorer.update(observation(scorer, constraints=False))
    snap = scorer.update(observation(scorer, time=2., constraints=True))
    assert snap['constraints_ok'] is False and snap['terminated']
    assert snap['status'] == 'failed' and snap['official_score'] == 0
    checks.append('hard_constraint_violation_latches_without_explicit_event')

    scorer = started('O07')
    events = [
        {'code': 'constraint:single_hand_file',
         'message': '文件盒抽出时另一只手承担载荷', 'sim_time': .8,
         'evidence': {'object': 'O15', 'auxiliary_hand_load_n': 3.}},
        {'code': 'fall', 'message': '机器人失去平衡', 'sim_time': 1.,
         'evidence': {'height_m': .2}},
    ]
    snap = scorer.update(observation(scorer, constraints=False, fatal_events=events))
    assert snap['fatal_events'] == events
    assert snap['fatal_events'][0]['evidence']['auxiliary_hand_load_n'] == 3.
    assert all(e['code'] != 'constraint_violation' for e in snap['fatal_events'])
    checks.append('explicit_first_failure_preserves_action_reason_evidence_and_event_order')

    scorer = started()
    scorer.update(observation(scorer))
    grade_all(scorer)
    snap = scorer.finish('timeout')
    assert snap['status'] == 'failed' and snap['official_score'] == 0
    close(snap['process_score'], 100)
    checks.append('timeout_is_valid_terminal_failure')

    scorer = started()
    scorer.update(observation(scorer, constraints=False))
    grade_all(scorer)
    snap = scorer.finish('system_error', invalid=True)
    assert snap['status'] == 'invalid' and snap['valid'] is False
    assert snap['official_score'] is None
    close(snap['process_score'], 100)
    checks.append('explicit_invalid_excludes_even_previously_latched_failure')

    scorer = started()
    obs = observation(scorer, terminal=False, valid=False,
                      system_error={'code': 'nonfinite_state', 'message': '非有限物理状态'})
    snap = scorer.update(obs)
    assert snap['status'] == 'invalid' and snap['valid'] is False
    assert snap['official_score'] is None and not snap['fatal_events']
    snap = scorer.update(observation(scorer, time=2., valid=True))
    assert snap['valid'] is False and snap['status'] == 'invalid'
    assert snap['system_error']['code'] == 'nonfinite_state'
    checks.append('observer_confirmed_system_invalidity_is_latched_and_never_zero_failure')

    for invalid_time in (float('nan'), float('inf'), 0.):
        scorer = started()
        scorer.update(observation(scorer, time=2., terminal=False))
        snap = scorer.update({'valid': False, 'sim_time': invalid_time,
                              'system_error': {'code': 'nonfinite_time'}})
        assert snap['valid'] is False and snap['status'] == 'invalid'
        assert snap['sim_time'] == 2. and snap['time_available'] is False
        assert snap['official_score'] is None
        json.dumps(snap, allow_nan=False)
    checks.append('invalid_clock_uses_last_finite_time_without_preventing_invalid_record')

    scorer = started()
    obs = observation(scorer)
    obs['phases'][scorer.task['phases'][0]['id']]['complete'] = False
    scorer.update(obs)
    snap = scorer.finish('completed')
    assert snap['status'] == 'record_review' and snap['official_score'] is None
    assert snap['process_score'] is None
    fixed = apply_review(snap, {'reviewer': 'fixture', 'note': '确认先前阶段记录缺失',
        'phases': {scorer.task['phases'][0]['id']: {'complete': True,
                   'evidence': {'video_frame': 42}}}})
    assert fixed['status'] == 'success_pending_quality'
    assert snap['phases'][0]['complete'] is False
    assert fixed['phases'][0]['evidence'] == snap['phases'][0]['evidence']
    assert fixed['phases'][0]['review_evidence'] == {'video_frame': 42}
    checks.append('atlas_terminal_incomplete_stage_requires_record_review')

    scorer = started()
    scorer.update({'sim_time': 1., 'terminal': True, 'constraints_ok': True})
    snap = scorer.finish('completed')
    assert snap['status'] == 'pending_phases' and snap['official_score'] is None
    scorer = started()
    scorer.update({'sim_time': 1.})
    snap = scorer.finish('user_stop')
    assert snap['status'] == 'pending_judgement' and snap['official_score'] is None
    checks.append('missing_required_flags_remain_blank')

    missing = [{'code': 'missing_magnet', 'message': '无磁吸机制', 'required': True}]
    scorer = started('O03')
    snap = scorer.update(observation(scorer, terminal=False, complete=False,
                                     unavailable=missing))
    assert snap['status'] == 'unmeasurable' and snap['valid'] is None
    assert snap['official_score'] is None
    snap = scorer.finish('user_stop')
    assert snap['status'] == 'unmeasurable' and snap['official_score'] is None
    scorer = started('O03')
    scorer.update(observation(scorer, terminal=False, complete=False, unavailable=missing))
    snap = scorer.finish('timeout')
    assert snap['status'] == 'unmeasurable' and snap['official_score'] is None
    checks.append('required_missing_mechanism_is_not_zero_score_failure')

    scorer = started()
    snap = scorer.update(observation(scorer, unavailable=[{
        'code': 'optional_quality', 'required': False, 'message': '人工质量尚未评分'}]))
    assert snap['valid'] is True and snap['ready_to_finish']
    assert scorer.finish('completed')['status'] == 'success_pending_quality'
    scorer = started()
    scorer.update(observation(scorer, unavailable=missing))
    snap = scorer.update(observation(scorer, time=2., unavailable=[]))
    assert snap['valid'] is True and snap['ready_to_finish']
    checks.append('optional_missing_quality_does_not_invalidate_and_mechanism_can_recover')

    scorer = started()
    snap = scorer.update(observation(scorer, unavailable=missing,
        fatal_events=[{'code': 'fall', 'message': '已确认跌倒'}]))
    assert snap['status'] == 'failed' and snap['official_score'] == 0
    assert scorer.finish('fatal_event')['status'] == 'failed'
    checks.append('confirmed_fatal_failure_priority_over_missing_measurements')

    scorer = started()
    scorer.update(observation(scorer))
    raw = scorer.finish('completed')
    original = deepcopy(raw)
    reviewed = apply_quality(raw, {p['id']: {'F': 70, 'B': 90}
                                  for p in raw['phases']}, reviewer='Alice', note='视频复核')
    assert raw == original and reviewed['review_applied']
    assert reviewed['review_history'][0]['reviewer'] == 'Alice'
    assert reviewed['status'] == 'success'
    close(reviewed['official_score'], (4*70+3*90)/7)
    assert all(p['quality_source']['kind'] == 'manual_review' for p in reviewed['phases'])
    checks.append('offline_review_is_separate_copy_with_provenance')

    scorer = started()
    pid = scorer.task['phases'][0]['id']
    components = {
        'fluency': {'smoothness': 100, 'continuity': 80, 'pathEconomy': 50,
                    'timeEfficiency': 0},
        'stability': {'balance': 100, 'objectRelation': 50, 'contact': 0}}
    snap = scorer.set_quality(pid, components=components)
    close(snap['phases'][0]['F'], (100+80+50+0)/4)
    close(snap['phases'][0]['B'], (100+50+0)/3)
    close(snap['phases'][0]['quality'], (100+80+50+0+100+50+0)/7)
    snap = scorer.set_quality(pid, components={'fluency': {'smoothness': 100}})
    assert snap['phases'][0]['F'] == 100.
    assert snap['phases'][0]['B'] == 50.
    assert snap['phases'][0]['quality'] == 62.5
    checks.append('manual_components_equal_and_missing_renormalized')

    scorer = started()
    before = scorer.snapshot()
    for invalid in (-1, 101, float('nan'), float('inf'), True, '100'):
        expect_error(lambda value=invalid: scorer.set_quality(pid, F=value, B=100))
    expect_error(lambda: scorer.set_quality(pid, components={'bogus': {}}))
    assert scorer.snapshot() == before
    expect_error(lambda: scorer.update({'sim_time': 1., 'phases': {'bad': {'complete': True}}}))
    expect_error(lambda: scorer.update({'sim_time': 1., 'fatal_events': [{}]}))
    assert scorer.snapshot() == before
    scorer.update(observation(scorer, time=2.))
    before = scorer.snapshot()
    expect_error(lambda: scorer.update({'sim_time': 1.}))
    assert scorer.snapshot() == before
    checks.append('bad_inputs_rejected_atomically_without_partial_mutation')

    frozen = scorer.finish('completed')
    assert scorer.update({'sim_time': 100., 'constraints_ok': False}) == frozen
    assert scorer.finish('system_error', invalid=True) == frozen
    mutated = scorer.snapshot()
    mutated['phases'][0]['complete'] = False
    assert scorer.snapshot() == frozen
    checks.append('finished_observation_freeze_idempotent_finish_detached_snapshots')

    scorer = started()
    scorer.update(observation(scorer, constraints=False))
    frozen = scorer.finish('fatal_event')
    expect_error(lambda: apply_review(frozen, {'terminated': False}))
    expect_error(lambda: apply_review(frozen, {'constraints_ok': True}))
    reviewed = apply_review(frozen, {'valid': False, 'reviewer': 'fixture',
                                   'note': '执行环境故障记录核查'})
    assert reviewed['status'] == 'invalid' and reviewed['official_score'] is None
    assert frozen['status'] == 'failed' and frozen['official_score'] == 0
    checks.append('review_cannot_erase_fatal_or_constraint_failure_but_can_mark_invalid')

    scorer = started(thresholds={'hold_s': .5})
    assert scorer.snapshot()['thresholds']['calibrated'] is False
    scorer.update(observation(scorer))
    grade_all(scorer)
    assert scorer.finish('completed')['status'] == 'success'
    defaults = load_thresholds()
    assert defaults['values']['hold_s'] == 1
    assert defaults['values']['forbidden_contact_force_n'] is None
    assert set(defaults['values']) == set(defaults['units'])
    expect_error(lambda: TaskScorer('BAD'))
    expect_error(lambda: TaskScorer('H01', mode='unknown'))
    checks.append('custom_thresholds_retained_candidate_not_an_automatic_scoring_veto')

    # JSON serialization is part of the scoring panel / episode sidecar contract.
    json.dumps(reviewed, ensure_ascii=False, allow_nan=False)
    checks.append('snapshot_json_serializable')
    return {'status': 'PASS', 'checks_passed': len(checks), 'checks': checks,
            'rubric_sha256': SOURCE_RUBRIC_SHA256,
            'task_count': len(rubric['tasks']),
            'phase_count': sum(len(t['phases']) for t in rubric['tasks']),
            'baseline_task_count': 40, 'baseline_phase_count': 131,
            'unchanged_baseline_tasks_preserved': True,
            'baseline_tasks_revised': ['O08', 'O09'],
            'extension_task_count': len(extension_ids),
            'simulation_started': False, 'dds_started': False,
            'thresholds_calibrated': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    report = run_checks()
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        path = args.output_dir / 'task_scoring_check.json'
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f"PASS {report['checks_passed']} checks; {report['task_count']} tasks / {report['phase_count']} phases; no simulator or DDS")


if __name__ == '__main__':
    main()
