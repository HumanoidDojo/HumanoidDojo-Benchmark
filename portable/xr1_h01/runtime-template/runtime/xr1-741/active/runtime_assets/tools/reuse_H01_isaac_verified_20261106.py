#!/usr/bin/env python3
"""Publish previously rendered Isaac RGB only after exact saved-input equivalence.

This task-specific helper performs no rendering and starts no Isaac/GPU process.
Run under the exact historical eval.py read-only overlay used by the clean runner.
"""
import argparse
import copy
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pyarrow.parquet as pq
from g1_deferred_autorender import render_job_lock
from g1_deferred_episode import (_atomic, _read, _sha, existing_episode_publication,
                                 publication_path, publish_episode_rgb, validate_saved_episode)

CAMERAS = {'ego_view', 'left_wrist', 'right_wrist'}
BINDINGS = ('episode_index', 'frame_count', 'sidecar_sha256', 'parquet_sha256',
            'ordered_state_hashes_sha256')
IMMUTABLE = ('manifest_sha256', 'sidecar_sha256', 'ordered_state_hashes_sha256',
             'frame_count', 'fps', 'appearance_profile', 'epoch', 'discarded')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def batch_path(root, row):
    return Path(row.get('batch_read_path', root / row['batch'])).resolve()


def mappings(target, source):
    originals = {str(Path(r['source']).resolve()): r for r in
                 _read(source / 'meta/clean_sources.json')['sources'] if r.get('batch')}
    jobs = []
    for row in _read(target / 'meta/clean_sources.json')['sources']:
        if not row.get('batch') or not row.get('kept'):
            continue
        old = originals[str(Path(row['source']).resolve())]
        selected = set(row.get('selected_local_indices', row['old_to_local'].values()))
        old_selected = set(old.get('selected_local_indices', old['old_to_local'].values()))
        pairs = []
        for original, local in row['old_to_local'].items():
            if local in selected:
                previous = int(old['old_to_local'][str(original)])
                require(previous in old_selected, 'Source episode was excluded from old clean view')
                pairs.append({'original_episode_index': int(original),
                              'target_episode_index': int(local), 'source_episode_index': previous})
        require(len(pairs) == row['kept'], 'Target selection count mismatch')
        jobs.append({'target_batch': str(batch_path(target, row)),
                     'source_batch': str(batch_path(source, old)), 'pairs': pairs})
    require(len(jobs) == 3 and sum(len(j['pairs']) for j in jobs) == 52,
            'This helper requires exactly the selected three batches / 52 episodes')
    return jobs


def original_report(source, publication):
    recorded = Path(publication['source_report'])
    # The review backup moved the whole batch; preserve the exact stage suffix.
    parts = recorded.parts
    require('.deferred_render' in parts, 'Original report is outside deferred stage')
    report = source.joinpath(*parts[parts.index('.deferred_render'):]).resolve()
    require(report.is_relative_to(source) and report.is_file(), 'Original report missing')
    require(_sha(report) == publication['render_report_sha256'], 'Original report SHA mismatch')
    return report


def check_pair(target, source, pair):
    from render_g1_deferred_dataset import _same_camera_metadata
    ti, si = pair['target_episode_index'], pair['source_episode_index']
    saved = validate_saved_episode(target, ti)
    old = validate_saved_episode(source, si)
    publication = existing_episode_publication(source, si, refresh_metadata=False)
    require(publication is not None, 'Source native publication is incomplete')
    for key in IMMUTABLE:
        require(saved[key] == old[key], 'Saved input differs: ' + key)
    require(set(saved['videos']) == set(old['videos']) == CAMERAS, 'Camera set differs')
    require(saved['manifest'] == old['manifest'], 'Manifest values differ')
    require(saved['metadata']['expected_video_features'] == old['metadata']['expected_video_features'],
            'Camera feature declarations differ')
    require(saved['metadata']['expected_video_modality'] == old['metadata']['expected_video_modality'],
            'Camera modality declarations differ')
    new_table, old_table = pq.read_table(saved['parquet_path']), pq.read_table(old['parquet_path'])
    require(new_table.schema.equals(old_table.schema, check_metadata=False), 'Parquet schemas differ')
    changed = [name for name in new_table.column_names if not new_table[name].equals(old_table[name])]
    require(set(changed) <= {'index', 'episode_index'}, 'Parquet physical column differs: ' + str(changed))
    report_path = original_report(source, publication)
    report = _read(report_path)
    plan_path = report_path.with_name('render_plan.json')
    plan = _read(plan_path)
    require(report.get('status') == 'complete' and report.get('physics_steps') == 0
            and publication.get('physics_steps') == 0, 'Original report is not completed zero-step output')
    require(report.get('manifest_sha256') == old['manifest_sha256']
            and float(report.get('fps', 0)) == old['fps']
            and len(report.get('episodes', [])) == 1, 'Original report manifest/fps/scope differs')
    require(plan.get('raw_info_sha256') == report.get('raw_info_sha256')
            and len(plan.get('episodes', [])) == 1, 'Original plan/info binding differs')
    require(plan.get('manifest_sha256') == old['manifest_sha256']
            and plan.get('manifest') == old['manifest']
            and float(plan.get('fps', 0)) == old['fps']
            and set(plan.get('camera_names', [])) == CAMERAS, 'Original plan capture binding differs')
    require(_same_camera_metadata(report.get('camera_metadata'), old['manifest']['camera_metadata']),
            'Original report camera calibration differs')
    rendered = report['episodes'][0]
    for key in BINDINGS:
        require(rendered.get(key) == old[key] == plan['episodes'][0].get(key),
                'Original report/plan saved binding differs: ' + key)
    require(set(rendered['videos']) == set(publication['videos']) == CAMERAS,
            'Original report camera coverage differs')
    for camera, video in publication['videos'].items():
        expected = rendered['videos'][camera]
        path = (source / video['relative_path']).resolve()
        require(path.is_relative_to(source) and path.stat().st_size == video['size_bytes'],
                'Original published video size/path differs')
        shape = saved['metadata']['expected_video_features']['observation.images.' + camera]['shape']
        for key, value in [('sha256', _sha(path)), ('frame_count', saved['frame_count']),
                           ('fps', saved['fps']), ('width', shape[1]), ('height', shape[0])]:
            require(video.get(key) == expected.get(key) == value, 'Original video binding differs: ' + key)
    row = {**pair, 'manifest_sha256': saved['manifest_sha256'],
           'sidecar_sha256': saved['sidecar_sha256'], 'frame_count': saved['frame_count'],
           'ordered_state_hashes_sha256': saved['ordered_state_hashes_sha256'],
           'target_parquet_sha256': saved['parquet_sha256'], 'source_parquet_sha256': old['parquet_sha256'],
           'parquet_comparison': 'exact' if not changed else 'index_only', 'changed_columns': changed,
           'exact_compared_columns': [n for n in new_table.column_names if n not in changed],
           'fps': saved['fps'], 'appearance_profile': saved['appearance_profile'],
           'source_publication_path': str(publication_path(source, si)),
           'source_publication_sha256': _sha(publication_path(source, si)),
           'source_report_path': str(report_path), 'source_report_sha256': _sha(report_path),
           'source_plan_sha256': _sha(plan_path), 'videos': copy.deepcopy(publication['videos'])}
    return row, saved, publication, report


def worker(args):
    job = _read(args.job)
    target, source = Path(job['target_batch']), Path(job['source_batch'])
    directory = args.audit_dir / 'batches' / target.name
    directory.mkdir(parents=True, exist_ok=True)
    if args.batch_audit:
        rows = []
        for pair in job['pairs']:
            row, _, publication, _ = check_pair(target, source, pair)
            evidence = directory / f"episode_{pair['target_episode_index']:06d}"
            evidence.mkdir(exist_ok=True)
            for origin, name in [(Path(row['source_publication_path']), 'original_publication.json'),
                                 (Path(row['source_report_path']), 'original_render_report.json'),
                                 (Path(row['source_report_path']).with_name('render_plan.json'), 'original_render_plan.json')]:
                shutil.copy2(origin, evidence / name)
            rows.append(row)
            print(f"AUDIT {target.name} {pair['target_episode_index']}: {row['parquet_comparison']}", flush=True)
        _atomic(directory / 'audit.json', {'target_batch': str(target), 'source_batch': str(source), 'episodes': rows})
        return
    audited = _read(directory / 'audit.json')['episodes']
    with render_job_lock(target):
        for pair, evidence in zip(job['pairs'], audited):
            row, saved, publication, original = check_pair(target, source, pair)
            require(row == evidence, 'Audited source/input changed before publication')
            prior = existing_episode_publication(target, pair['target_episode_index'], refresh_metadata=False)
            provenance = {'source_batch': str(source), 'source_episode_index': pair['source_episode_index'],
                          'source_publication_sha256': row['source_publication_sha256'],
                          'source_report_sha256': row['source_report_sha256'], 'audit_directory': str(directory)}
            if prior:
                require(prior.get('reused_from') == provenance, 'Existing target publication lacks this reuse audit')
                continue
            stage = directory / f"episode_{pair['target_episode_index']:06d}" / 'publication_stage'
            stage.mkdir(parents=True, exist_ok=True)
            adapted = copy.deepcopy(original)
            adapted.update(kind='verified_isaac_output_reuse', raw_dataset=str(target),
                           raw_info_sha256=saved['raw_info_sha256'], reuse_verified_unix_s=time.time(),
                           fresh_isaac_render=False, reused_from=provenance,
                           input_equivalence=row, index_remap=pair)
            rendered = adapted['episodes'][0]
            for key in BINDINGS:
                rendered[key] = saved[key]
            for camera, video in publication['videos'].items():
                path = stage / 'videos' / (camera + '.mp4')
                origin = source / video['relative_path']
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists():
                    require(_sha(path) == video['sha256'], 'Existing staged video differs')
                else:
                    try:
                        os.link(origin, path)
                    except OSError:
                        shutil.copy2(origin, path)
                rendered['videos'][camera]['path'] = str(path.relative_to(stage))
                rendered['videos'][camera]['relative_path'] = saved['videos'][camera]
            _atomic(stage / 'render_report.json', adapted)
            result = publish_episode_rgb(target, stage, pair['target_episode_index'])
            result['reused_from'] = provenance
            _atomic(publication_path(target, pair['target_episode_index']), result)
            print(f"PUBLISH {target.name} {pair['target_episode_index']}: verified existing Isaac RGB", flush=True)


def snapshot(target, jobs, audit):
    destination = audit / 'before'
    if (destination / 'snapshot.json').exists():
        return _read(destination / 'snapshot.json')
    require(not destination.exists(), 'Incomplete existing before snapshot; use a new audit directory')
    destination.mkdir(parents=True)
    for name in ('meta', 'data'):
        shutil.copytree(target / name, destination / 'root' / name, copy_function=shutil.copy2)
    for job in jobs:
        batch = Path(job['target_batch'])
        shutil.copytree(batch / 'meta', destination / 'batches' / batch.name / 'meta', copy_function=shutil.copy2)
    files = {str(p.relative_to(destination)): {'sha256': _sha(p), 'size_bytes': p.stat().st_size}
             for p in sorted(destination.rglob('*')) if p.is_file()}
    record = {'created_unix_s': time.time(), 'target': str(target), 'files': files}
    _atomic(destination / 'snapshot.json', record)
    return record


def run(args):
    import prepare_H01_clean
    from render_H01_clean_batches import source_command
    target, source, audit = args.dataset.resolve(), args.source_dataset.resolve(), args.audit_dir.resolve()
    require(target != source and audit.is_relative_to(target / 'provenance'), 'Invalid target/source/audit paths')
    audit.mkdir(parents=True, exist_ok=True)
    jobs = mappings(target, source)
    with render_job_lock(target):
        before = snapshot(target, jobs, audit)
        _atomic(audit / 'job.json', {'status': 'auditing', 'kind': 'verified_isaac_output_reuse',
                                    'target': str(target), 'source_dataset': str(source), 'jobs': jobs})
        commands = []
        for job in jobs:
            path = audit / (Path(job['target_batch']).name + '.job.json')
            _atomic(path, job)
            command = source_command(Path(job['target_batch']), [])
            prefix = command[:command.index('--') + 1] if command[0] == 'bwrap' else []
            # Fail source writes at OS level even if a future validator changes.
            if prefix:
                prefix = prefix[:-1] + ['--ro-bind', job['source_batch'], job['source_batch'], '--']
            else:
                prefix = ['bwrap', '--bind', '/', '/', '--dev-bind', '/dev', '/dev',
                          '--ro-bind', job['source_batch'], job['source_batch'], '--']
            commands.append(prefix + [sys.executable, str(Path(__file__).resolve()),
                                     '--job', str(path), '--audit-dir', str(audit)])
        for command in commands:
            subprocess.run(command + ['--batch-audit'], check=True)
        rows = [r for j in jobs for r in _read(audit / 'batches' / Path(j['target_batch']).name / 'audit.json')['episodes']]
        counts = {name: sum(r['parquet_comparison'] == name for r in rows) for name in ('exact', 'index_only')}
        require(counts == {'exact': 42, 'index_only': 10}, 'Unexpected Parquet equivalence counts: ' + str(counts))
        _atomic(audit / 'all_inputs_verified.json', {'episodes': 52, 'videos': 156, 'parquet_comparisons': counts})
        _atomic(target / 'meta/render_job.json', {'status': 'publishing_verified_reuse', 'audit': str(audit),
                                                'pid': os.getpid(), 'fresh_isaac_render': False})
        for command in commands:
            subprocess.run(command + ['--batch-publish'], check=True)
        prepare_H01_clean.ROOT = target
        prepare_H01_clean.sync()
        final = _read(target / 'meta/render_status.json')
        require(final['status'] == 'complete' and final['total_episodes'] == final['rendered_episodes'] == 52
                and final['total_videos'] == 156, 'Final clean dataset is incomplete')
        parquet_checks = {}
        for relative, record in before['files'].items():
            backup = audit / 'before' / relative
            require(_sha(backup) == record['sha256'], 'Before snapshot changed: ' + relative)
            if relative.startswith('root/data/'):
                current = target / relative.removeprefix('root/')
                require(pq.read_table(current).equals(pq.read_table(backup), check_metadata=True),
                        'Root Parquet values changed after synchronization: ' + relative)
                parquet_checks[str(current.relative_to(target))] = {
                    'before_sha256': record['sha256'], 'after_sha256': _sha(current), 'all_values_equal': True}
        require(len(parquet_checks) == 52, 'Root Parquet snapshot count differs')
        summary = {'status': 'complete', 'kind': 'verified_isaac_output_reuse', 'fresh_isaac_render': False,
                   'episodes': 52, 'videos': 156, 'audit': str(audit), 'completed_unix_s': time.time(),
                   'parquet_comparisons': counts, 'root_parquet_checks': parquet_checks, 'jobs': jobs}
        _atomic(audit / 'job.json', summary)
        _atomic(target / 'meta/render_job.json', {k: v for k, v in summary.items() if k != 'root_parquet_checks'})
        print('COMPLETE: 52 episodes / 156 videos; verified existing Isaac output; no fresh rendering', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--source-dataset', type=Path)
    parser.add_argument('--audit-dir', type=Path, required=True)
    parser.add_argument('--job', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--batch-audit', action='store_true')
    mode.add_argument('--batch-publish', action='store_true')
    args = parser.parse_args()
    if args.batch_audit or args.batch_publish:
        require(args.job is not None, 'Batch mode requires --job')
        worker(args)
    else:
        require(args.dataset is not None and args.source_dataset is not None, 'Dataset paths required')
        run(args)


if __name__ == '__main__':
    main()
