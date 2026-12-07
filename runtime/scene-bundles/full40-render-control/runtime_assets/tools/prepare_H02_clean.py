"""Build a reviewed, renderable H02 subset without changing source datasets.

The raw clean collection preserves complete captured episodes, including native
duplicates and sampling gaps. It is NOT a gap-free training view. The saved
continuous segment plan is intended for a later post-render training export;
no interpolation, video clipping, action transformation or training occurs here.
Default execution validates and writes a plan only; --apply publishes a copy.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import tempfile
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from g1_filter_discarded import (read_json, read_rows, write_json, write_rows,
                                 sha256, data_path, index_stats, _check_closed)
from g1_deferred_episode import validate_saved_episode
from g1_scene_recording import decode_scene_snapshot

HERE = Path(__file__).resolve().parent
DEFAULT_SELECTION = Path('/home/wbc/文档/ChatGPT/导航部署/output/H02-visibility-audit-20261107/selected-episodes.json')
TASK = 'Pick up the bowl from the table and place it in the kitchen sink.'
CAMERAS = ['ego_view', 'left_wrist', 'right_wrist']
GROUPS = {'preferred': 17, 'identifiable_during_grasp': 48}
REQUIRED = {'observation.state', 'observation.eef_state', 'action.wbc',
            'action.motion_token', 'teleop.smpl_joints', 'teleop.smpl_pose',
            'teleop.body_quat_w', 'teleop.left_hand_joints', 'teleop.right_hand_joints',
            'observation.root_orientation', 'observation.projected_gravity',
            'observation.cpp_rotation_offset', 'observation.init_base_quat',
            'observation.scene.sequence', 'observation.scene.sim_time_s',
            'observation.scene.source_unix_s', 'timestamp', 'frame_index',
            'episode_index', 'index', 'task_index'}
BOUNDARY = ['info.json', 'episodes.jsonl', 'episodes_stats.jsonl',
            'deferred_render.json', 'tasks.jsonl', 'cameras.json', 'modality.json',
            'tactile.json', 'scene_recording/source.json', 'scene_recording/source_link.json']
JUMP_KEYS = ['action.wbc', 'observation.state', 'observation.eef_state',
             'action.motion_token', 'teleop.smpl_joints', 'teleop.smpl_pose',
             'teleop.body_quat_w', 'teleop.left_hand_joints', 'teleop.right_hand_joints']


def boundary(source):
    paths = BOUNDARY + (['collection_status.json'] if (source/'meta/collection_status.json').exists() else [])
    return {name: sha256(source/'meta'/name) for name in paths}


def assert_separate(destination, sources):
    for source in sources:
        if destination == source or destination.is_relative_to(source) or source.is_relative_to(destination):
            raise ValueError('Output must be separate from every original source dataset')


def _jump(table, before, after):
    result = {}
    for key in JUMP_KEYS:
        a = np.asarray(table[key][before].as_py(), dtype=float).reshape(-1)
        b = np.asarray(table[key][after].as_py(), dtype=float).reshape(-1)
        diff = b-a
        result[key] = {'l2': float(np.linalg.norm(diff)),
                       'max_abs': float(np.max(np.abs(diff), initial=0)),
                       'dimensions': len(diff)}
    return result


def inspect_continuity(table, gap_s):
    sim = np.asarray(table['observation.scene.sim_time_s'].to_pylist(), dtype=float).reshape(-1)
    timestamp = np.asarray(table['timestamp'].to_pylist(), dtype=float).reshape(-1)
    sequence = np.asarray(table['observation.scene.sequence'].to_pylist(), dtype=np.int64).reshape(-1)
    dt = np.diff(sim)
    if np.any(dt < -1e-9) or np.any(np.diff(sequence) < 0):
        raise ValueError('Scene time or sequence moves backwards')
    gaps, segments, start = [], [], 0
    for before in np.flatnonzero(dt > gap_s+1e-6):
        before = int(before); after = before+1
        gaps.append({'before_frame': before, 'after_frame': after,
            'before_sim_s': float(sim[before]), 'after_sim_s': float(sim[after]),
            'sim_gap_s': float(dt[before]),
            'before_video_s': float(timestamp[before]), 'after_video_s': float(timestamp[after]),
            'recorded_timestamp_gap_s': float(timestamp[after]-timestamp[before]),
            'sequence_gap': int(sequence[after]-sequence[before]),
            'adjacent_column_deltas': _jump(table, before, after)})
        segments.append((start, after)); start = after
    segments.append((start, table.num_rows))
    return {'gap_threshold_s': gap_s, 'max_positive_sim_gap_s': float(max(dt, default=0)),
            'duplicate_sim_time_pairs': int(np.count_nonzero(abs(dt) < 1e-9)),
            'duplicate_sequence_pairs': int(np.count_nonzero(np.diff(sequence) == 0)),
            'sim_start_s': float(sim[0]), 'sim_end_s': float(sim[-1]),
            'gaps': gaps, 'continuous_segments': [
                {'segment_index': j, 'start_frame_inclusive': a, 'end_frame_exclusive': b,
                 'frame_count': b-a, 'sim_start_s': float(sim[a]), 'sim_end_s': float(sim[b-1]),
                 'source_video_start_s': float(timestamp[a]),
                 'source_video_last_frame_s': float(timestamp[b-1])}
                for j, (a, b) in enumerate(segments)]}


def _finite_table(table):
    problems = []
    for key in table.column_names:
        try:
            values = np.asarray(table[key].to_pylist(), dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'Unexpected nonnumeric training column {key}') from exc
        count = int(np.count_nonzero(~np.isfinite(values)))
        if count:
            problems.append({'column': key, 'nonfinite_values': count})
    if problems:
        raise ValueError(f'Nonfinite Parquet values: {problems}')


def _finite_scene(sidecar):
    # decode_scene_snapshot verifies the exact raw-state digest and identities.
    # The binary numeric payload consists of little-endian float64 qpos/qvel.
    with Path(sidecar).open() as stream:
        for index, line in enumerate(stream):
            snapshot = json.loads(line)['snapshot']
            raw = decode_scene_snapshot(snapshot)
            size, = struct.unpack('!I', raw[:4])
            values = np.frombuffer(raw[4+size:], dtype='<f8')
            if not np.all(np.isfinite(values)):
                raise ValueError(f'Nonfinite captured scene state at frame {index}')


def make_plan(selection, group, datasets, destination, gap_s=.1):
    selected = read_json(selection)
    rows = selected.get(group)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f'No reviewed episodes for selection group {group}')
    identities = [(r['dataset'], r['episode_index']) for r in rows]
    if len(set(identities)) != len(rows):
        raise ValueError('Selection contains duplicate dataset/episode entries')
    preferred = {(r['dataset'], r['episode_index']) for r in selected['preferred']}
    visible = {(r['dataset'], r['episode_index']) for r in selected['identifiable_during_grasp']}
    if not preferred <= visible:
        raise ValueError('Preferred group must be a subset of identifiable_during_grasp')
    if len(rows) != GROUPS[group]:
        raise ValueError(f'{group} must contain the reviewed {GROUPS[group]} episodes')
    source_paths = sorted({(datasets/r['dataset']).resolve() for r in rows})
    assert_separate(destination, source_paths)
    source_info = {}
    baseline = None
    for source in source_paths:
        info, deferred = read_json(source/'meta/info.json'), read_json(source/'meta/deferred_render.json')
        _check_closed(source, deferred)
        if (info.get('codebase_version') != 'v2.1' or deferred.get('camera_mode') != 'deferred'
                or info.get('total_videos', 0) or deferred.get('rgb_available')):
            raise ValueError(f'{source.name}: expected sealed unrendered LeRobot v2.1 capture')
        if read_rows(source/'meta/tasks.jsonl') != [{'task_index': 0, 'task': TASK}]:
            raise ValueError(f'{source.name}: English task metadata mismatch')
        if set(deferred.get('expected_camera_names', [])) != set(CAMERAS):
            raise ValueError(f'{source.name}: three-camera rig missing')
        if not REQUIRED <= info['features'].keys():
            raise ValueError(f'{source.name}: missing Groot/SONIC fields {REQUIRED-info["features"].keys()}')
        schema = {'fps': info['fps'], 'features': info['features'],
                  'cameras': read_json(source/'meta/cameras.json'),
                  'modality': read_json(source/'meta/modality.json')}
        if baseline is None:
            baseline = schema
        elif schema != baseline:
            raise ValueError(f'{source.name}: feature/fps/camera/modality mismatch')
        source_info[source.name] = {'source_dataset': str(source), 'boundary': boundary(source),
            'manifest_sha256': deferred['manifest_sha256'], 'fps': info['fps']}
    episodes, seen_epoch, seen_payload = [], {}, {}
    for new, row in enumerate(rows):
        source = (datasets/row['dataset']).resolve(); old = row['episode_index']
        saved = validate_saved_episode(source, old, verify_sources=False)
        if saved['discarded']:
            raise ValueError(f'{source.name}/{old}: explicitly discarded')
        if Path(row['parquet_path']).resolve() != Path(saved['parquet_path']).resolve():
            raise ValueError('Selection Parquet path does not match named source/episode')
        table = pq.read_table(saved['parquet_path'])
        _finite_table(table); _finite_scene(saved['sidecar_path'])
        if table['episode_index'].to_pylist() != [old]*table.num_rows or set(table['task_index'].to_pylist()) != {0}:
            raise ValueError('Original episode/task column association mismatch')
        episode_meta = [r for r in read_rows(source/'meta/episodes.jsonl') if r['episode_index'] == old][0]
        if episode_meta.get('tasks') != [TASK]:
            raise ValueError('Episode English task metadata mismatch')
        folder = source/'meta/motion_quality/episodes'/f'{old:06d}'
        binding, result = read_json(folder/'binding.json'), read_json(folder/'result.json')
        outcome = result['outcome']
        if (binding.get('discarded') is not False or binding.get('status') != 'complete'
                or binding.get('evidence_complete') is not True or binding.get('epoch') != saved['epoch']
                or binding.get('source', {}).get('sealed') is not True
                or result.get('episode_id') != saved['epoch'] or result.get('task_id') != 'H02'
                or outcome.get('success') is not True or outcome.get('status') != 'success'
                or outcome.get('finish_reason') != 'completed' or outcome.get('terminal') is not True
                or outcome.get('execution_valid') is not True or outcome.get('constraints_ok') is not True
                or outcome.get('terminated') is not False or outcome.get('fatal_events')):
            raise ValueError(f'{source.name}/{old}: not a retained sealed formally successful H02 episode')
        trace_sha = sha256(folder/'trace.jsonl')
        if (binding.get('trace_sha256') != trace_sha or binding.get('result_sha256') != sha256(folder/'result.json')
                or result.get('trace', {}).get('sha256') != trace_sha or result['trace'].get('complete') is not True):
            raise ValueError('Quality result/trace hash or seal mismatch')
        identity = saved['epoch']
        payload = saved['ordered_state_hashes_sha256']
        if identity in seen_epoch or payload in seen_payload:
            raise ValueError(f'Duplicate producer epoch or state payload: {source.name}/{old}')
        seen_epoch[identity] = new; seen_payload[payload] = new
        continuity = inspect_continuity(table, gap_s)
        episodes.append({'episode_index': new, 'source_dataset': str(source), 'source_episode_index': old,
            'parent_epoch': saved['epoch'], 'task_id': 'H02', 'task': TASK,
            'source_success': True, 'source_status': outcome['status'],
            'source_official_score': outcome.get('official_score'), 'frame_count': saved['frame_count'],
            'source_parquet_sha256': saved['parquet_sha256'], 'source_sidecar_sha256': saved['sidecar_sha256'],
            'ordered_state_hashes_sha256': payload, 'manifest_sha256': saved['manifest_sha256'],
            'source_trace_sha256': trace_sha, 'source_result_sha256': binding['result_sha256'],
            'quality_collection_complete': binding.get('collection_complete'),
            'quality_partial': binding.get('partial'), 'continuity': continuity})
        print(f'Validated {new+1}/{len(rows)} {source.name}/{old}: {len(continuity["gaps"])} gaps', flush=True)
    for source in source_paths:
        if boundary(source) != source_info[source.name]['boundary']:
            raise ValueError('Source metadata changed during validation; retry')
    gaps = sum(len(e['continuity']['gaps']) for e in episodes)
    return {'schema_version': 1, 'kind': 'reviewed-H02-renderable-raw-subset-plan',
        'created_unix_s': time.time(), 'selection_file': str(selection), 'selection_sha256': sha256(selection),
        'selection_group': group, 'destination': str(destination), 'task': TASK,
        'total_episodes': len(episodes), 'total_frames': sum(e['frame_count'] for e in episodes),
        'source_datasets': source_info, 'episodes': episodes,
        'quality_summary': {'finite_parquet_and_scene_state': True, 'retained_formally_successful': True,
            'unique_producer_epochs': True, 'unique_ordered_state_payloads': True,
            'gap_threshold_s': gap_s, 'gaps_over_threshold': gaps,
            'episodes_with_gaps': sum(bool(e['continuity']['gaps']) for e in episodes),
            'continuous_segment_count': sum(len(e['continuity']['continuous_segments']) for e in episodes),
            'ready_for_temporal_training': gaps == 0},
        'policy': {'source_modified': False, 'physics_steps': 0, 'interpolation': False,
            'frames_removed': False, 'native_duplicates_preserved': True,
            'raw_subset_has_complete_captured_episode_rows': True,
            'training_view': 'After render, split Parquet and all three videos at saved gap boundaries; '
                'no training sample or action horizon may cross a segment boundary. Short-segment policy awaits trainer horizon.',
            'camera_visibility_scope': selected.get('criterion'),
            'original_rgb_present_at_selection': selected.get('original_head_video_present')}}


def build_batch(source, target, selected, plan):
    """Copy selected immutable evidence; derive only dataset associations."""
    import g1_dataset_subset_metadata as auxiliary
    info, deferred = read_json(source/'meta/info.json'), read_json(source/'meta/deferred_render.json')
    original_rows = {r['episode_index']: r for r in read_rows(source/'meta/episodes.jsonl')}
    original_stats = {r['episode_index']: r for r in read_rows(source/'meta/episodes_stats.jsonl')}
    mapping = {old: new for new, old in enumerate(sorted(selected))}
    count = sum(original_rows[old]['length'] for old in mapping)
    (target/'meta/scene_recording').mkdir(parents=True)
    for filename in ['source.json', 'source_link.json']:
        shutil.copy2(source/'meta/scene_recording'/filename, target/'meta/scene_recording'/filename)
    shutil.copy2(source/'meta/tasks.jsonl', target/'meta/tasks.jsonl')
    new_info = copy.deepcopy(info)
    new_info.update(total_episodes=len(mapping), total_frames=count, total_videos=0,
        total_chunks=math.ceil(len(mapping)/int(info['chunks_size'])),
        splits={'train': f'0:{len(mapping)}'}, discarded_episode_indices=[])
    write_json(target/'meta/info.json', new_info)
    for name in BOUNDARY:
        origin = source/'meta'/name
        if origin.exists():
            destination = target/'provenance/source_meta'/name
            destination.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(origin, destination)
    # This newer website status is session-scoped, never active subset state.
    # Admit it only as archived evidence, without changing the shared helper.
    collection = source/'meta/collection_status.json'
    if collection.exists():
        shutil.copy2(collection, target/'provenance/source_meta/collection_status.json')
    accepted = auxiliary.CORE_META
    try:
        auxiliary.CORE_META = accepted | {'collection_status.json'}
        audit = auxiliary.copy_subset_metadata(source, target, mapping)
    finally:
        auxiliary.CORE_META = accepted
    write_json(target/'meta/subset_metadata_audit.json', audit)
    rows, stats, offset = [], [], 0
    evidence = {(e['source_dataset'], e['source_episode_index']): e for e in plan['episodes']}
    for old, new in mapping.items():
        original = evidence[(str(source), old)]
        if sha256(data_path(source, info, old)) != original['source_parquet_sha256']:
            raise ValueError('Source Parquet changed since plan')
        quality = source/'meta/motion_quality/episodes'/f'{old:06d}'
        if (sha256(quality/'trace.jsonl') != original['source_trace_sha256']
                or sha256(quality/'result.json') != original['source_result_sha256']):
            raise ValueError('Source quality evidence changed since plan')
        episode = copy.deepcopy(original_rows[old]); episode['episode_index'] = new; rows.append(episode)
        length = episode['length']; table = pq.read_table(data_path(source, info, old))
        for key, values in [('episode_index', [new]*length), ('index', range(offset, offset+length))]:
            field = table.schema.field(key)
            table = table.set_column(table.schema.get_field_index(key), field, pa.array(values, type=field.type))
        path = data_path(target, new_info, new); path.parent.mkdir(parents=True, exist_ok=True); pq.write_table(table, path)
        scene = target/'scene_state'/f'episode_{new:06d}.jsonl'; scene.parent.mkdir(exist_ok=True)
        shutil.copy2(source/'scene_state'/f'episode_{old:06d}.jsonl', scene)
        if sha256(scene) != original['source_sidecar_sha256']:
            raise ValueError('Copied scene state changed')
        if not table.drop(['episode_index', 'index']).equals(pq.read_table(data_path(source, info, old)).drop(['episode_index', 'index'])):
            raise ValueError('Training payload changed while remapping indices')
        stat = copy.deepcopy(original_stats[old]); stat['episode_index'] = new
        stat['stats']['episode_index'] = index_stats(new, length, constant=True)
        stat['stats']['index'] = index_stats(offset, length); stats.append(stat); offset += length
    write_rows(target/'meta/episodes.jsonl', rows); write_rows(target/'meta/episodes_stats.jsonl', stats)
    deferred['episodes'] = {str(new): dict(copy.deepcopy(deferred['episodes'][str(old)]), episode_index=new)
                            for old, new in mapping.items()}
    deferred['sampling_gaps'] = {str(mapping[int(k)]): v for k, v in deferred.get('sampling_gaps', {}).items() if int(k) in mapping}
    deferred.update(sealed=True, quality_complete=all(v.get('quality_complete') is True for v in deferred['episodes'].values()),
        status='pending', rgb_status='pending', rgb_available=False, rendered_episode_indices=[],
        pending_episode_indices=list(range(len(mapping))))
    write_json(target/'meta/deferred_render.json', deferred)
    for new in mapping.values():
        validate_saved_episode(target, new, verify_sources=False)
    write_json(target/'meta/subset_provenance.json', {'schema_version': 1, 'original_dataset': str(source),
        'selection_group': plan['selection_group'], 'old_to_local': mapping,
        'source_metadata_boundary': plan['source_datasets'][source.name]['boundary'],
        'immutable_capture_bytes_preserved': True, 'only_parquet_episode_and_global_index_changed': True})
    return {'source': str(source), 'batch': str(target.relative_to(target.parents[2])),
            'total': info['total_episodes'], 'kept': len(mapping), 'frames': count,
            'old_to_local': {str(k): v for k, v in mapping.items()}}


def apply_plan(plan, *, allow_sampling_gaps=False):
    destination = Path(plan['destination'])
    if plan['quality_summary']['gaps_over_threshold'] and not allow_sampling_gaps:
        raise ValueError('Sampling gaps require --allow-sampling-gaps for raw render-only publication')
    if destination.exists():
        raise FileExistsError(f'Refusing to overwrite existing destination: {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    grouped = defaultdict(list)
    for episode in plan['episodes']:
        grouped[episode['source_dataset']].append(episode['source_episode_index'])
    stage = Path(tempfile.mkdtemp(prefix='.'+destination.name+'.tmp-', dir=destination.parent))
    try:
        sources = []
        for path, selected in sorted(grouped.items()):
            source = Path(path)
            if boundary(source) != plan['source_datasets'][source.name]['boundary']:
                raise ValueError('Source metadata changed since plan')
            sources.append(build_batch(source, stage/'provenance/batches'/source.name, selected, plan))
        write_json(stage/'meta/clean_sources.json', {'schema_version': 1, 'created_unix_s': time.time(),
            'selection_rule': plan['selection_group'], 'sources': sources})
        # Existing merge preserves all non-index columns and copies mutable
        # associations into new files. Immutable within-output links never point
        # to originals; no original source file is hardlinked or modified.
        import prepare_H01_clean as collection
        previous = collection.ROOT
        try:
            collection.ROOT = stage; collection.sync()
        finally:
            collection.ROOT = previous
        source_lookup = {(e['source_dataset'], e['source_episode_index']): e for e in plan['episodes']}
        associations = read_rows(stage/'meta/episode_sources.jsonl')
        segments = []
        for row in associations:
            parent = source_lookup[(row['source_dataset'], row['source_episode_index'])]
            row.update(parent_epoch=parent['parent_epoch'], source_success=True,
                       source_status=parent['source_status'], source_official_score=parent['source_official_score'])
            for segment in parent['continuity']['continuous_segments']:
                segments.append(dict(segment, parent_episode_index=row['episode_index'],
                    parent_epoch=parent['parent_epoch'], source_dataset=row['source_dataset'],
                    source_episode_index=row['source_episode_index'], source_success=True,
                    standalone_task_success=False, parent_success_is_not_segment_success=True))
        write_rows(stage/'meta/episode_sources.jsonl', associations)
        write_rows(stage/'meta/training_segments_plan.jsonl', segments)
        write_json(stage/'meta/clean_plan.json', plan)
        shutil.copy2(plan['selection_file'], stage/'provenance/selected-episodes.json')
        write_json(stage/'meta/training_readiness.json', {
            'status': 'requires_gap_segment_training_view' if plan['quality_summary']['gaps_over_threshold'] else 'raw_rgb_pending',
            'rgb_available': False, 'ready_for_groot_sonic_training': False,
            'raw_episode_sampling_gaps_preserved': True, 'summary': plan['quality_summary'],
            'segment_plan': 'meta/training_segments_plan.jsonl',
            'required_next_steps': ['render three cameras with one worker',
                'derive a separate temporal training view with video/Parquet segment boundaries',
                'verify trainer action horizons cannot cross source sampling gaps']})
        info = read_json(stage/'meta/info.json')
        if info['total_episodes'] != plan['total_episodes'] or info['total_frames'] != plan['total_frames']:
            raise ValueError('Published subset count mismatch')
        for source in grouped:
            if boundary(Path(source)) != plan['source_datasets'][Path(source).name]['boundary']:
                raise ValueError('Source metadata changed during copy; refusing publication')
        stage.rename(destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return destination


def sync(destination):
    """Refresh the root after per-source batches receive verified RGB output."""
    import prepare_H01_clean as collection
    previous = collection.ROOT
    try:
        collection.ROOT = destination; collection.sync()
    finally:
        collection.ROOT = previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection', type=Path, default=DEFAULT_SELECTION)
    parser.add_argument('--group', choices=GROUPS, default='identifiable_during_grasp')
    parser.add_argument('--datasets-dir', type=Path, default=HERE/'datasets')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--plan-out', type=Path)
    parser.add_argument('--gap-threshold-s', type=float, default=.1)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--allow-sampling-gaps', action='store_true',
                        help='Preserve and flag gaps in a render-only raw subset; does not declare training readiness')
    parser.add_argument('--sync', action='store_true')
    args = parser.parse_args()
    destination = (args.output_dir or args.datasets_dir/f'H02_bowl_to_sink_server_head{GROUPS[args.group]}_clean').resolve()
    if args.sync:
        sync(destination); return
    if not math.isfinite(args.gap_threshold_s) or args.gap_threshold_s <= 0:
        parser.error('--gap-threshold-s must be finite and positive')
    plan = make_plan(args.selection.resolve(), args.group, args.datasets_dir.resolve(), destination, args.gap_threshold_s)
    plan_out = args.plan_out or args.selection.parent/f'clean{GROUPS[args.group]}-plan.json'
    write_json(plan_out, plan)
    if args.apply:
        print('Publishing independent raw subset: '+str(destination), flush=True)
        apply_plan(plan, allow_sampling_gaps=args.allow_sampling_gaps)
    print(json.dumps({'mode': 'applied' if args.apply else 'plan_only', 'plan': str(plan_out),
        'destination': str(destination), 'episodes': plan['total_episodes'], 'frames': plan['total_frames'],
        'quality': plan['quality_summary']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
