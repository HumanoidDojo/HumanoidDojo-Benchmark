"""Compare complete local batches with one and two workers on independent raw copies.

The input dataset is read-only. Existing RGB/publication state is stripped only
from two new copies. A speedup is reported only after equal fresh work completes
and the existing renderer's publication/state/video integrity checks pass.
"""
import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import uuid

HERE = Path(__file__).resolve().parent
IDENTITY_FIELDS = ('episode_index', 'frame_count', 'fps', 'manifest_sha256',
                   'sidecar_sha256', 'parquet_sha256', 'ordered_state_hashes_sha256',
                   'discarded')


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                     allow_nan=False) + '\n')
    temporary.replace(path)


def file_sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def source_inventory(root):
    """Hash every input file, including old videos; never follow dataset links."""
    root = Path(root).resolve()
    rows = []
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError(f'Dataset symlinks are not supported for an isolated comparison: {path}')
        if path.is_file():
            rows.append({'path': path.relative_to(root).as_posix(),
                         'size': path.stat().st_size, 'sha256': file_sha256(path)})
    raw = json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()
    return {'files': rows, 'files_sha256': hashlib.sha256(raw).hexdigest(),
            'file_count': len(rows), 'bytes': sum(row['size'] for row in rows)}


def work_identity(raw, episodes, path_map=None):
    """Existing core verifies source/state bindings and complete Parquet rows."""
    from g1_deferred_episode import validate_saved_episode
    result = []
    for episode in episodes:
        saved = validate_saved_episode(raw, episode, path_map=path_map)
        row = {key: saved[key] for key in IDENTITY_FIELDS}
        row['camera_names'] = list(saved['manifest']['camera_names'])
        row['camera_metadata'] = saved['manifest']['camera_metadata']
        result.append(row)
    return result


def assert_fresh(raw, episodes):
    """A comparison must actually render; a resumed/skipped batch is not equal work."""
    raw = Path(raw)
    info = read_json(raw / 'meta/info.json')
    meta = read_json(raw / 'meta/deferred_render.json')
    if int(info.get('total_videos', 0)) != 0:
        raise ValueError('Comparison clone still declares existing videos')
    if any(feature.get('dtype') in {'video', 'image'} for feature in info.get('features', {}).values()):
        raise ValueError('Comparison clone still has RGB features')
    if meta.get('rgb_available') is not False or meta.get('rendered_episode_indices', []):
        raise ValueError('Comparison clone still declares rendered episodes')
    if (raw / 'videos').exists() and any((raw / 'videos').rglob('*')):
        raise ValueError('Comparison clone still contains video files')
    for episode in episodes:
        marker = raw / 'meta/episode_render' / f'episode_{episode:06d}.json'
        if marker.exists():
            raise ValueError(f'Comparison clone still has publication state: {marker}')


def verify_publications(raw, episodes, path_map=None):
    """Reuse core SHA/count/FPS/size checks, exclusively on the new output copy."""
    from g1_deferred_episode import existing_episode_publication, refresh_published_metadata
    refresh_published_metadata(raw)
    result = []
    for episode in episodes:
        record = existing_episode_publication(raw, episode, path_map=path_map,
                                              refresh_metadata=False)
        if record is None or record.get('status') != 'complete':
            raise ValueError(f'No verified complete RGB publication for episode {episode}')
        result.append({'episode_index': episode, 'frame_count': record['frame_count'],
                       'manifest_sha256': record['manifest_sha256'],
                       'parquet_sha256': record['parquet_sha256'],
                       'sidecar_sha256': record['sidecar_sha256'],
                       'ordered_state_hashes_sha256': record['ordered_state_hashes_sha256'],
                       'videos': {name: {key: video[key] for key in
                                          ('frame_count', 'fps', 'height', 'width', 'sha256')}
                                  for name, video in record['videos'].items()}})
    return result


def stop_child(process, tracking=None, grace_s=30):
    """Identity-checked descendants include Isaac's independent child session."""
    from g1_local_render_parallel import stop_owned_tree
    stop_owned_tree(process, tracking, grace_s=grace_s)


def launch_local(command, log_path):
    """Stream the existing CLI progress to the terminal and an independent log."""
    from g1_local_render_parallel import track_owned_tree
    process = None
    tracking = None
    tracker = None
    stopped = threading.Event()
    tracking_errors = []
    with Path(log_path).open('x') as log:
        try:
            process = subprocess.Popen(command, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True,
                                       errors='replace', bufsize=1, start_new_session=True)
            tracking = track_owned_tree(process)

            def track():
                while not stopped.wait(.2):
                    try:
                        track_owned_tree(process, tracking)
                    except Exception as exc:
                        tracking_errors.append(f'{type(exc).__name__}: {exc}')
                        return

            # Read-only /proc sampling must continue when Isaac is silent.
            tracker = threading.Thread(target=track, daemon=True)
            tracker.start()
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end='', flush=True)
            code = process.wait()
            if tracking_errors:
                raise RuntimeError('Owned process tracking failed: ' + tracking_errors[0])
            return code
        finally:
            stopped.set()
            if tracker is not None:
                tracker.join(timeout=2)
            # Even a failed CLI may leave a known separate-session descendant.
            # Never scan for or signal unrelated simulation processes.
            if process is not None:
                stop_child(process, tracking, grace_s=30)
            if process is not None and process.stdout is not None:
                process.stdout.close()


def validate_run_report(value, workers, episodes, identity):
    if value.get('status') != 'complete' or value.get('workers') != workers:
        raise ValueError('Worker batch did not complete with the requested worker count')
    if value.get('selected_episodes') != episodes:
        raise ValueError('Worker batches did not select the same episode prefix')
    if value.get('rendered_episode_indices') != episodes:
        raise ValueError('Every selected episode must be newly rendered')
    if value.get('skipped_episode_indices') != [] or value.get('failed_episode_indices') != []:
        raise ValueError('Skipped/failed episodes invalidate the speed comparison')
    rows = value.get('results', [])
    if len(rows) != len(episodes) or {row.get('episode_index') for row in rows} != set(episodes):
        raise ValueError('Per-episode results have missing or duplicate entries')
    by_index = {row['episode_index']: row for row in rows}
    for expected in identity:
        row = by_index[expected['episode_index']]
        if (row.get('status') != 'complete' or row.get('already_complete') is not False
                or row.get('frame_count') != expected['frame_count']):
            raise ValueError('Per-episode result is skipped, failed, or has the wrong frame count')
    for field in ('elapsed_s', 'preflight_elapsed_s', 'render_elapsed_s'):
        value_ = value.get(field)
        if isinstance(value_, bool) or not isinstance(value_, (int, float)) or not math.isfinite(value_) or value_ < 0:
            raise ValueError(f'Missing/invalid batch timing: {field}')
    if value['elapsed_s'] <= 0 or value['render_elapsed_s'] <= 0:
        raise ValueError('Nonpositive elapsed time cannot produce a speedup')


def compare(args, *, clone=None, identity=None, publications=None, launch=None):
    """Optional dependency injection is for CPU tests; CLI always uses real core."""
    if clone is None:
        from g1_local_render_parallel import clone_raw_dataset
        clone = clone_raw_dataset
    identity = identity or work_identity
    publications = publications or verify_publications
    launch = launch or launch_local
    started = time.monotonic()
    raw = args.dataset.expanduser().resolve(strict=True)
    if not raw.is_dir():
        raise ValueError('Input must be a complete sealed raw dataset directory')
    destination = args.output_dir.expanduser().absolute()
    if destination.resolve().is_relative_to(raw):
        raise ValueError('Comparison output must be outside the input dataset')
    if destination.exists():
        raise FileExistsError(f'Comparison output must not exist: {destination}')
    if args.path_map is not None:
        args.path_map = args.path_map.expanduser().resolve(strict=True)
    if args.isaac_python is not None:
        args.isaac_python = args.isaac_python.expanduser().resolve(strict=True)
    info = read_json(raw / 'meta/info.json')
    meta = read_json(raw / 'meta/deferred_render.json')
    if meta.get('camera_mode') != 'deferred' or meta.get('sealed') is not True:
        raise ValueError('Input dataset must be sealed after collection in deferred mode')
    from g1_deferred_autorender import process_identity
    collector = read_json(raw / 'meta/scene_recording/source_link.json').get('collector', {})
    if (collector.get('pid') is not None and collector.get('proc_start_ticks') is not None
            and process_identity(collector['pid']) == str(collector['proc_start_ticks'])):
        raise ValueError('Input dataset collector is still active; finish collection before comparison')
    count = int(info.get('total_episodes', 0))
    count = min(count, args.limit) if args.limit is not None else count
    if count < 2:
        raise ValueError('At least two saved selected episodes are required to compare workers=1/2')
    episodes = list(range(count))
    audit_start = time.monotonic()
    before = source_inventory(raw)
    audit_before_s = time.monotonic() - audit_start
    destination.mkdir(parents=True, exist_ok=False)
    report_path = destination / 'comparison.json'
    report = {'schema_version': 1, 'kind': 'g1-local-render-worker-comparison',
              'status': 'preparing', 'valid_comparison': False, 'source_dataset': str(raw),
              'output_dir': str(destination), 'selected_episodes': episodes,
              'order': [int(item) for item in args.order.split(',')],
              'argv': getattr(args, 'command_argv', list(sys.argv)),
              'started_unix_s': time.time(), 'source_before': before,
              'source_audit_before_elapsed_s': audit_before_s,
              'source_untouched': None, 'cases': {}, 'whole_batch_speedup_1_over_2': None,
              'render_speedup_1_over_2': None,
              'cache_policy': 'No cache flush; sequential same-host runs; order is recorded. '
                              'OS/shader caches can favor the later run. This is one paired trial.',
              'timing_scope': 'Worker elapsed_s includes its preflight and worker setup. '
                              'Independent input-copy time and source-integrity audits are separate. '
                              'render_elapsed_s is defined by the local worker CLI, including its worker clones/merge.',
              'implementation_sha256': {name: file_sha256(HERE / name) if (HERE / name).is_file() else None for name in
                                        ('g1_local_render_compare.py', 'g1_local_render.py',
                                         'g1_local_render_parallel.py')}}
    atomic_json(report_path, report)
    interrupted = False
    try:
        verify_start = time.monotonic()
        expected = identity(raw, episodes, args.path_map)
        report['work_identity'] = expected
        report['selected_frames_per_camera'] = sum(row['frame_count'] for row in expected)
        report['input_validation_elapsed_s'] = time.monotonic() - verify_start
        # Prepare both complete raw copies before either GPU experiment starts.
        for workers in (1, 2):
            case_dir = destination / f'workers_{workers}'
            case_dir.mkdir()
            copied = case_dir / 'raw'
            copy_start = time.monotonic()
            clone_report = clone(raw, copied)
            copy_elapsed = time.monotonic() - copy_start
            assert_fresh(copied, episodes)
            cloned_identity = identity(copied, episodes, args.path_map)
            if cloned_identity != expected:
                raise ValueError('Cloning changed original source/state/Parquet work identity')
            report['cases'][str(workers)] = {'status': 'ready', 'workers': workers,
                'dataset': str(copied), 'copy_elapsed_s': copy_elapsed,
                'copy_report': clone_report, 'report_path': str(case_dir / 'batch.json'),
                'log_path': str(case_dir / 'batch.log')}
            atomic_json(report_path, report)
        report['status'] = 'running'
        for workers in report['order']:
            case = report['cases'][str(workers)]
            command = [sys.executable, '-u', str(HERE / 'g1_local_render.py'),
                       case['dataset'], '--workers', str(workers), '--limit', str(count),
                       '--report-path', case['report_path']]
            if args.isaac_python is not None:
                command.extend(['--isaac-python', str(args.isaac_python)])
            if args.path_map is not None:
                command.extend(['--path-map', str(args.path_map)])
            case.update(status='running', command=command)
            atomic_json(report_path, report)
            print(f'开始 workers={workers}：{count} 条完整重渲染；数据副本 {case["dataset"]}', flush=True)
            run_start = time.monotonic()
            try:
                case['returncode'] = launch(command, Path(case['log_path']))
                case['subprocess_wall_s'] = time.monotonic() - run_start
                if Path(case['report_path']).is_file():
                    case['batch_report'] = read_json(case['report_path'])
                if case['returncode'] != 0:
                    raise RuntimeError(f'Worker CLI exited with status {case["returncode"]}; see {case["log_path"]}')
                value = case.get('batch_report', {})
                validate_run_report(value, workers, episodes, expected)
                publication_start = time.monotonic()
                case['verified_publications'] = publications(Path(case['dataset']), episodes, args.path_map)
                if identity(Path(case['dataset']), episodes, args.path_map) != expected:
                    raise ValueError('Rendering changed raw source/state/Parquet work identity')
                case.update(status='complete', publication_verification_elapsed_s=time.monotonic() - publication_start,
                            batch_elapsed_s=value['elapsed_s'], render_elapsed_s=value['render_elapsed_s'],
                            preflight_elapsed_s=value['preflight_elapsed_s'])
            except KeyboardInterrupt:
                case.update(status='cancelled', subprocess_wall_s=time.monotonic() - run_start)
                raise
            except Exception as exc:
                case.update(status='failed', reason=f'{type(exc).__name__}: {exc}',
                            subprocess_wall_s=time.monotonic() - run_start)
            atomic_json(report_path, report)
    except KeyboardInterrupt:
        interrupted = True
        report['status'] = 'cancelled'
    except Exception as exc:
        report.update(status='failed', reason=f'{type(exc).__name__}: {exc}')
    finally:
        after_start = time.monotonic()
        try:
            after = source_inventory(raw)
            report['source_after'] = after
            report['source_untouched'] = before == after
            if not report['source_untouched']:
                report['reason'] = 'Original input dataset changed during comparison; speedup is invalid'
        except Exception as exc:
            report['source_untouched'] = False
            report['source_audit_error'] = f'{type(exc).__name__}: {exc}'
        report['source_audit_after_elapsed_s'] = time.monotonic() - after_start
        complete = (not interrupted and report['source_untouched'] is True
                    and set(report['cases']) == {'1', '2'}
                    and all(case['status'] == 'complete' for case in report['cases'].values()))
        if complete:
            one, two = report['cases']['1'], report['cases']['2']
            report.update(status='complete', valid_comparison=True,
                          whole_batch_speedup_1_over_2=one['batch_elapsed_s'] / two['batch_elapsed_s'],
                          render_speedup_1_over_2=one['render_elapsed_s'] / two['render_elapsed_s'])
        elif report['status'] != 'cancelled':
            report['status'] = 'invalid_comparison'
        report['comparison_wall_s'] = time.monotonic() - started
        report['finished_unix_s'] = time.time()
        atomic_json(report_path, report)
    print(f'对比报告：{report_path}', flush=True)
    for workers in (1, 2):
        case = report['cases'].get(str(workers), {})
        if case.get('status') == 'complete':
            print(f'workers={workers}: 整批 {case["batch_elapsed_s"]:.2f}s，'
                  f'渲染阶段 {case["render_elapsed_s"]:.2f}s，'
                  f'预检 {case["preflight_elapsed_s"]:.2f}s，复制 {case["copy_elapsed_s"]:.2f}s', flush=True)
        else:
            print(f'workers={workers}: {case.get("status", "not_run")} {case.get("reason", "")}', flush=True)
    if report['valid_comparison']:
        print(f'整批加速比 1 worker / 2 workers = {report["whole_batch_speedup_1_over_2"]:.3f}x；'
              f'渲染阶段 = {report["render_speedup_1_over_2"]:.3f}x。缓存未清空，执行顺序 {args.order}。', flush=True)
    else:
        print('未形成有效完整对比，不报告加速比；原始数据未用于写回视频。', flush=True)
    return report, (130 if interrupted else 0 if report['valid_comparison'] else 1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--output-dir', type=Path, help='New comparison directory; must not already exist')
    parser.add_argument('--limit', type=int, help='Same first N saved episodes in both complete raw copies; minimum two')
    parser.add_argument('--order', choices=('1,2', '2,1'), default='1,2', help='Execution order; caches are not reset')
    parser.add_argument('--isaac-python', type=Path)
    parser.add_argument('--path-map', type=Path)
    args = parser.parse_args(argv)
    args.command_argv = [str(HERE / 'g1_local_render_compare.py'), *(argv if argv is not None else sys.argv[1:])]
    if args.limit is not None and args.limit < 2:
        parser.error('--limit must be at least 2 for a worker-count comparison')
    if args.output_dir is None:
        stamp = datetime.now().strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8]
        source = args.dataset.expanduser().resolve()
        args.output_dir = source.with_name(source.name + '_render_compare_' + stamp)

    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        return compare(args)[1]
    except KeyboardInterrupt:
        print('对比准备已取消；原始数据保留。', file=sys.stderr)
        return 130
    except Exception as exc:
        print(f'无法开始对比：{type(exc).__name__}: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
