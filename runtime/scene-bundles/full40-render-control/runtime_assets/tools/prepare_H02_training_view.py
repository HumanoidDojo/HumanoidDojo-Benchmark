"""Create frame-aligned training clips from rendered H02 demonstrations.

Scene-clock gaps are episode boundaries, never interpolated transitions.  Only
LeRobot indexing/clock columns change; every measured state/action value remains
identical to the corresponding parent row.  Source datasets are read-only.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

CAMERAS = ('ego_view', 'left_wrist', 'right_wrist')
PROMPT = 'Pick up the bowl from the table and place it in the kitchen sink.'
CLOCK_COLUMNS = {'episode_index', 'frame_index', 'index', 'timestamp'}


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def write_rows(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(v, ensure_ascii=False, allow_nan=False) + '\n' for v in values))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def slices(times, threshold, minimum):
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all():
        raise ValueError('A finite scene clock is required')
    delta = np.diff(times)
    breaks = np.flatnonzero((delta > threshold + 1e-8) | (delta < -1e-6)) + 1
    boundaries = [0, *breaks.tolist(), len(times)]
    intervals = [{'start': a, 'end': b, 'frames': b-a, 'retained': b-a >= minimum}
                 for a, b in zip(boundaries, boundaries[1:])]
    gaps = [{'before_frame': int(i-1), 'after_frame': int(i),
             'before_sim_s': float(times[i-1]), 'after_sim_s': float(times[i]),
             'gap_s': float(delta[i-1])} for i in breaks]
    return intervals, gaps


def numeric_stats(table):
    result = {}
    for field in table.schema:
        kind = field.type
        if pa.types.is_fixed_size_list(kind) or pa.types.is_list(kind):
            kind = kind.value_type
        if not (pa.types.is_integer(kind) or pa.types.is_floating(kind) or pa.types.is_boolean(kind)):
            continue
        value = np.asarray(table[field.name].to_pylist(), dtype=np.float64)
        if value.ndim == 1:
            value = value[:, None]
        if value.size == 0 or not np.isfinite(value).all():
            raise ValueError('Missing/nonfinite numeric evidence: ' + field.name)
        result[field.name] = {**{name: getattr(value, name)(axis=0).tolist()
                                for name in ('min', 'max', 'mean', 'std')},
                              'count': [table.num_rows]}
    return result


def plan(source, gap_s, minimum):
    source = Path(source).resolve()
    info = read(source / 'meta/info.json')
    links = {int(r['episode_index']): r for r in rows(source / 'meta/episode_sources.jsonl')}
    canonical_path = source / 'meta/clean_plan.json'
    canonical = {}
    if canonical_path.exists():
        canonical = {(Path(r['source_dataset']).name, int(r['source_episode_index'])): r
                     for r in read(canonical_path)['episodes']}
    result = []
    for episode in rows(source / 'meta/episodes.jsonl'):
        index, count = int(episode['episode_index']), int(episode['length'])
        path = source / info['data_path'].format(episode_index=index, episode_chunk=index // info['chunks_size'])
        table = pq.read_table(path, columns=['observation.scene.sim_time_s'])
        if table.num_rows != count:
            raise ValueError('Episode length mismatch: ' + str(path))
        times = table.column(0).to_numpy()
        intervals, gaps = slices(times, gap_s, minimum)
        if not any(x['retained'] for x in intervals):
            raise ValueError(f'Parent {index} has no usable interval of at least {minimum} frames')
        link = copy.deepcopy(links[index])
        origin = canonical.get((Path(link['source_dataset']).name, int(link['source_episode_index'])))
        if canonical and (origin is None or origin.get('source_success') is not True):
            raise ValueError('Parent is not bound to the selected successful source: ' + str(index))
        if origin:
            link.update(parent_epoch=origin['parent_epoch'], source_success=True,
                        source_status=origin['source_status'], source_official_score=origin['source_official_score'])
        result.append({'parent_episode_index': index, 'source': link,
                       'parent_epoch': link.get('parent_epoch'),
                       'parent_frames': count, 'intervals': intervals, 'gaps': gaps})
    return {'source': str(source), 'gap_threshold_s': gap_s, 'minimum_frames': minimum,
            'parent_episodes': len(result), 'segments': sum(x['retained'] for r in result for x in r['intervals']),
            'kept_frames': sum(x['frames'] for r in result for x in r['intervals'] if x['retained']),
            'excluded_short_frames': sum(x['frames'] for r in result for x in r['intervals'] if not x['retained']),
            'gaps': sum(len(r['gaps']) for r in result), 'episodes': result}


def trim_video(job):
    source, dest, start, end, fps = job
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix('.partial.mp4')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-i', str(source),
                    '-vf', f'trim=start_frame={start}:end_frame={end},setpts=N/({fps}*TB)',
                    '-an', '-c:v', 'libx264', '-threads', '1', '-preset', 'fast', '-crf', '18',
                    '-pix_fmt', 'yuv420p', '-r', str(fps), '-movflags', '+faststart', str(partial)], check=True)
    probe = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
                    '-show_entries', 'stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_read_frames',
                    '-of', 'json', str(partial)], check=True, capture_output=True, text=True).stdout)['streams'][0]
    if int(probe['nb_read_frames']) != end-start:
        raise ValueError('Video frame count mismatch: ' + str(partial))
    if probe['width'] != 640 or probe['height'] != 480 or probe['avg_frame_rate'] != f'{fps}/1':
        raise ValueError('Unexpected camera shape or frame rate: ' + str(partial))
    partial.replace(dest)
    return {'relative_path': str(dest), 'sha256': sha(dest), 'frame_count': end-start, 'probe': probe}


def build(source, destination, gap_s, minimum, workers):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists() or destination.is_relative_to(source):
        raise ValueError('Training destination must be new and outside the source')
    spec = plan(source, gap_s, minimum)
    info = read(source / 'meta/info.json')
    if read(source / 'meta/render_status.json')['status'] != 'complete':
        raise ValueError('Isaac rendering and publication must finish before training-view creation')
    for camera in CAMERAS:
        if info['features'].get('observation.images.'+camera, {}).get('dtype') != 'video':
            raise ValueError('Published camera feature missing: ' + camera)
    fps = int(info['fps'])
    publications = {r['parent_episode_index']: read(source / f"meta/render_publications/episode_{r['parent_episode_index']:06d}.json")
                    for r in spec['episodes']}
    destination.mkdir(parents=True)
    write(destination / 'provenance/segment_plan.json', spec)
    episode_rows, stats_rows, links, tasks = [], [], [], []
    jobs, pending, preserved_files = [], [], {}
    offset = 0
    for parent in spec['episodes']:
        old = parent['parent_episode_index']
        original_path = source / info['data_path'].format(episode_index=old, episode_chunk=old // info['chunks_size'])
        original_sha = sha(original_path)
        publication = publications[old]
        if publication['status'] != 'complete' or publication['parquet_sha256'] != original_sha:
            raise ValueError('Original publication integrity failed: ' + str(original_path))
        table = pq.read_table(original_path)
        if table['task_index'].null_count or any(value != 0 for value in table['task_index'].to_pylist()):
            raise ValueError('H02 training view requires the single declared task_index 0')
        preserved_files[str(original_path)] = original_sha
        videos = {}
        for camera in CAMERAS:
            record = publication['videos'][camera]
            path = source / record['relative_path']
            digest = sha(path)
            if digest != record['sha256'] or record['frame_count'] != table.num_rows:
                raise ValueError('Camera publication integrity failed: ' + str(path))
            preserved_files[str(path)] = digest
            videos[camera] = path
        for interval in parent['intervals']:
            if not interval['retained']:
                continue
            start, end = interval['start'], interval['end']
            count, new = end-start, len(episode_rows)
            segment = table.slice(start, count)
            for column, values in [('episode_index', [new]*count), ('frame_index', range(count)),
                                   ('index', range(offset, offset+count)), ('timestamp', np.arange(count)/fps)]:
                field = segment.schema.field(column)
                segment = segment.set_column(segment.schema.get_field_index(column), field, pa.array(values, type=field.type))
            measured = [name for name in table.column_names if name not in CLOCK_COLUMNS]
            if not segment.select(measured).equals(table.slice(start, count).select(measured)):
                raise AssertionError('A measured state/action value changed')
            sim = segment['observation.scene.sim_time_s'].to_numpy()
            if len(slices(sim, gap_s, minimum)[1]):
                raise AssertionError('An output segment crosses a scene-clock gap')
            relative = info['data_path'].format(episode_index=new, episode_chunk=new // info['chunks_size'])
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(segment, target)
            link = {'episode_index': new, 'parent_clean_episode_index': old, 'parent_source': parent['source'],
                    'parent_epoch': parent['parent_epoch'],
                    'parent_frame_start_inclusive': start, 'parent_frame_end_exclusive': end,
                    'frame_count': count, 'original_sim_time_start_s': float(sim[0]),
                    'original_sim_time_end_s': float(sim[-1]), 'parent_outcome': 'success',
                    'segment_outcome': 'not_independently_assessed', 'parent_parquet_sha256': original_sha}
            links.append(link)
            episode_rows.append({'episode_index': new, 'tasks': [PROMPT], 'length': count})
            stats_rows.append({'episode_index': new, 'stats': numeric_stats(segment)})
            jobs_for_segment = []
            for camera in CAMERAS:
                rel = info['video_path'].format(episode_index=new, episode_chunk=new // info['chunks_size'],
                                               video_key='observation.images.'+camera)
                jobs_for_segment.append(len(jobs))
                jobs.append((videos[camera], destination / rel, start, end, fps))
            pending.append({'index': new, 'frames': count, 'parquet': target, 'link': link, 'jobs': jobs_for_segment})
            offset += count
    with ThreadPoolExecutor(max_workers=workers) as executor:
        rendered = list(executor.map(trim_video, jobs))
    for entry in pending:
        camera_records = {}
        for camera, position in zip(CAMERAS, entry['jobs']):
            record = rendered[position]
            record['relative_path'] = str(Path(record['relative_path']).relative_to(destination))
            camera_records[camera] = record
        write(destination / f"meta/render_publications/episode_{entry['index']:06d}.json",
              {'schema_version': 1, 'kind': 'exact_parent_frame_slice_reencode', 'status': 'complete',
               'episode_index': entry['index'], 'frame_count': entry['frames'], 'fps': fps,
               'parquet_sha256': sha(entry['parquet']), 'source': entry['link'], 'videos': camera_records})
    for path, digest in preserved_files.items():
        if sha(path) != digest:
            raise AssertionError('A source file changed: ' + path)
    for name in ['cameras.json', 'modality.json', 'tactile.json']:
        shutil.copy2(source / 'meta' / name, destination / 'meta' / name)
    write_rows(destination / 'meta/tasks.jsonl', [{'task_index': 0, 'task': PROMPT}])
    write_rows(destination / 'meta/episodes.jsonl', episode_rows)
    write_rows(destination / 'meta/episodes_stats.jsonl', stats_rows)
    write_rows(destination / 'meta/episode_sources.jsonl', links)
    write(destination / 'meta/render_status.json', {'status': 'complete', 'total_episodes': len(links),
          'rendered_episodes': len(links), 'total_videos': len(links)*3, 'parent_episodes': spec['parent_episodes'],
          'method': 'exact frame-index trim, H264 reencode; no state/action interpolation'})
    info = copy.deepcopy(info)
    info.update(total_episodes=len(links), total_frames=offset, total_videos=len(links)*3,
                total_chunks=(len(links)+info['chunks_size']-1)//info['chunks_size'],
                discarded_episode_indices=[], splits={'train': f'0:{len(links)}'})
    info.pop('stats', None)
    info['script_config']['offline_render'] = {'status': 'complete', 'mode': 'isaac_parent_video_frame_slices',
         'rgb_available': True, 'capture_rgb_available': False, 'parent_episodes': spec['parent_episodes'],
         'rendered_episode_indices': list(range(len(links))), 'publication_directory': 'meta/render_publications'}
    info['training_cleaning'] = {'gap_threshold_s': gap_s, 'minimum_segment_frames': minimum,
         'parent_episodes': spec['parent_episodes'], 'gap_count': spec['gaps'],
         'interpolation': False, 'measured_columns_changed': False,
         'global_statistics': 'must be generated for this training view by the installed GR00T reader'}
    write(destination / 'meta/info.json', info)
    audit = {'status': 'complete', 'created_unix_s': time.time(), 'source': str(source),
         'destination': str(destination), 'parent_episodes': spec['parent_episodes'], 'training_segments': len(links),
         'training_frames': offset, 'excluded_short_frames': spec['excluded_short_frames'],
         'total_videos': len(jobs), 'original_files_sha256': preserved_files, 'source_unchanged': True,
         'all_measured_state_action_columns_identical': True, 'gaps_crossed_by_output_segments': 0,
         'new_segment_is_not_claimed_as_an_independent_success': True}
    write(destination / 'provenance/cleaning_report.json', audit)
    shutil.copy2(__file__, destination / 'provenance/prepare_training_view.py')
    manifest = {'schema_version': 1, 'hash': 'sha256', 'root': '.',
                'scope': 'all upload files except this manifest; GR00T statistics are generated separately', 'files': {}}
    for path in sorted(destination.rglob('*')):
        if path.is_file():
            manifest['files'][str(path.relative_to(destination))] = {'sha256': sha(path), 'size_bytes': path.stat().st_size}
    write(destination / 'provenance/upload_manifest.json', manifest)
    print(json.dumps({k: v for k, v in audit.items() if k != 'original_files_sha256'}, ensure_ascii=False), flush=True)
    return audit


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--gap-threshold-s', type=float, default=.1)
    parser.add_argument('--min-frames', type=int, required=True, help='At least the installed model action horizon')
    parser.add_argument('--video-workers', type=int, default=3)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    if args.gap_threshold_s <= 0 or args.min_frames < 1 or args.video_workers < 1:
        parser.error('Threshold, minimum frames and workers must be positive')
    if args.plan_only:
        value = plan(args.source, args.gap_threshold_s, args.min_frames)
        if args.output_dir:
            write(args.output_dir / 'segment_plan.json', value)
        print(json.dumps({k: v for k, v in value.items() if k != 'episodes'}, ensure_ascii=False))
    else:
        if args.output_dir is None:
            parser.error('--output-dir is required')
        build(args.source, args.output_dir, args.gap_threshold_s, args.min_frames, args.video_workers)
