"""Isolated local RGB workers with serial, evidence-checked publication.

This module deliberately leaves the manifest-hashed renderer unchanged. Each
worker renders a physical copy of the saved raw files. Only the parent writes
videos or RGB metadata into the source dataset, while holding its batch lock.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import uuid


def _read(path):
    return json.loads(Path(path).read_text())


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def _atomic(path, value):
    from g1_deferred_episode import _atomic as write
    write(path, value)


def _canonical_info(info, metadata):
    """Remove only the RGB fields the existing publisher owns.

    A published feature must retain the declared capture-time descriptor. Its
    generated codec metadata is the sole permitted feature-level difference.
    Unknown RGB descriptors/fields are not silently discarded.
    """
    value = copy.deepcopy(info)
    expected = metadata.get('expected_video_features', {})
    for key, declaration in expected.items():
        feature = value.get('features', {}).pop(key, None)
        if feature is not None:
            base = {k: v for k, v in feature.items() if k != 'info'}
            declared = {k: v for k, v in declaration.items() if k != 'info'}
            if base != declared:
                raise ValueError('Published video descriptor changed: ' + key)
            details = feature.get('info')
            if details is not None and details != declaration.get('info'):
                shape = declaration['shape']
                expected_details = {'video.height': shape[0], 'video.width': shape[1],
                    'video.codec': details.get('video.codec'), 'video.pix_fmt': 'yuv420p',
                    'video.is_depth_map': False, 'video.fps': float(info['fps']),
                    'video.channels': 3, 'has_audio': False}
                if details != expected_details or details.get('video.codec') not in ('h264', 'hevc'):
                    raise ValueError('Unexpected renderer video metadata: ' + key)
    value.pop('total_videos', None)
    script = value.get('script_config')
    if isinstance(script, dict):
        script.pop('offline_render', None)
        if not script:
            value.pop('script_config', None)
    return value


_DEFERRED_RENDER_KEYS = frozenset(('rgb_available', 'render_mode', 'rgb_status',
    'rendered_episode_indices', 'pending_episode_indices', 'assembled_unix_s',
    'source_raw_dataset', 'source_raw_info_sha256', 'render_report_sha256',
    'render_report_path', 'producer_seal_path'))
_TACTILE_RENDER_KEYS = frozenset(('rgb_available', 'no_images', 'capture_rgb_available',
                                 'capture_camera_mode', 'render_mode'))


def _protected_metadata(raw):
    raw = Path(raw)
    metadata = _read(raw / 'meta/deferred_render.json')
    info = _read(raw / 'meta/info.json')
    deferred = {k: v for k, v in metadata.items() if k not in _DEFERRED_RENDER_KEYS}
    if deferred.get('sealed') is True and not deferred.get('errors') and deferred.get('status') in ('complete', 'pending'):
        deferred['status'] = 'pending'
    modality = _read(raw / 'meta/modality.json')
    if modality.get('video', {}) not in ({}, metadata.get('expected_video_modality', {})):
        raise ValueError('Unexpected renderer modality descriptors')
    modality.pop('video', None)
    tactile_path = raw / 'meta/tactile.json'
    tactile = None
    if tactile_path.exists():
        tactile = {k: v for k, v in _read(tactile_path).items() if k not in _TACTILE_RENDER_KEYS}
    return {'info': _canonical_info(info, metadata), 'deferred': deferred,
            'modality': modality, 'tactile': tactile,
            'source_sha256': _sha(raw / 'meta/scene_recording/source.json'),
            'source_link_sha256': _sha(raw / 'meta/scene_recording/source_link.json'),
            'episodes_sha256': _sha(raw / 'meta/episodes.jsonl')}


def _relative_data(info, episode):
    from g1_deferred_episode import _relative
    return _relative(info, episode)


def clone_raw_dataset(source, destination, selected_episodes=None):
    """Create a fresh raw view using independent bytes, never writable links.

    Selected clones retain the complete capture metadata/counts but copy only
    those episodes' Parquet/state files. This is intentional: the existing
    single-episode renderer reads and validates just its selected sealed row.
    """
    source = Path(source).resolve()
    destination = Path(destination).resolve()
    if destination.exists() or destination.is_relative_to(source):
        raise ValueError('Clone destination must be absent and outside its source dataset')
    info = _read(source / 'meta/info.json')
    metadata = _read(source / 'meta/deferred_render.json')
    if metadata.get('camera_mode') != 'deferred':
        raise ValueError('Only deferred raw recordings can be cloned')
    total = int(info.get('total_episodes', 0))
    selected = list(range(total)) if selected_episodes is None else list(selected_episodes)
    if len(set(selected)) != len(selected) or any(type(i) is not int or not 0 <= i < total for i in selected):
        raise ValueError('Invalid clone episode selection')
    protected = _protected_metadata(source)
    files = set()
    skip_meta = {'episode_render', 'local_render_runs', 'auto_render.json', 'auto_render_handoff.json'}
    for directory, dirs, names in os.walk(source / 'meta', followlinks=False):
        directory = Path(directory)
        if directory == source / 'meta':
            dirs[:] = [name for name in dirs if name not in skip_meta]
        for name in dirs:
            if (directory / name).is_symlink():
                raise ValueError('Metadata directory symlink is unsupported: ' + str(directory / name))
        for name in names:
            relative = (directory / name).relative_to(source)
            if directory == source / 'meta' and name in skip_meta:
                continue
            if relative.as_posix() in ('meta/scene_recording/render_report.json', 'meta/scene_recording/producer_seal.json'):
                continue
            files.add(relative)
    for index in selected:
        files.add(Path(_relative_data(info, index)))
        files.add(Path('scene_state') / f'episode_{index:06d}.jsonl')
    destination.mkdir(parents=True, exist_ok=False)
    copied_bytes = 0
    for relative in sorted(files):
        origin = (source / relative).resolve()
        if not origin.is_relative_to(source) or not origin.is_file():
            raise ValueError('Clone file is missing or escapes source: ' + str(relative))
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(origin, target)
        copied_bytes += origin.stat().st_size
    clone_info = _canonical_info(info, metadata)
    clone_info['total_videos'] = 0
    _atomic(destination / 'meta/info.json', clone_info)
    clone_meta = {k: v for k, v in metadata.items() if k not in _DEFERRED_RENDER_KEYS}
    clone_meta['rgb_available'] = False
    if clone_meta.get('sealed') is True and not clone_meta.get('errors') and clone_meta.get('status') in ('complete', 'pending'):
        clone_meta['status'] = 'pending'
    _atomic(destination / 'meta/deferred_render.json', clone_meta)
    modality = _read(destination / 'meta/modality.json')
    modality['video'] = {}
    _atomic(destination / 'meta/modality.json', modality)
    tactile_path = destination / 'meta/tactile.json'
    if tactile_path.exists():
        tactile = _read(tactile_path)
        for key in _TACTILE_RENDER_KEYS:
            tactile.pop(key, None)
        tactile.update(rgb_available=False, no_images=True, capture_rgb_available=False,
                       capture_camera_mode='deferred')
        _atomic(tactile_path, tactile)
    if _protected_metadata(destination) != protected:
        raise ValueError('Raw clone changed protected capture metadata')
    result = {'schema_version': 1, 'source': str(source), 'dataset': str(destination),
        'selected_episodes': selected, 'copied_file_count': len(files), 'copied_bytes': copied_bytes,
        'canonical_info_sha256': _json_sha(protected['info']),
        'protected_metadata_sha256': _json_sha(protected),
        'clone_raw_info_sha256': _sha(destination / 'meta/info.json')}
    _atomic(destination / 'clone_provenance.json', result)
    return result


def clone_snapshot(raw, episode, destination, *, path_map=None):
    from g1_deferred_episode import validate_saved_episode
    result = clone_raw_dataset(raw, destination, selected_episodes=[episode])
    saved = validate_saved_episode(destination, episode, path_map=path_map)
    result.update(episode_index=episode, frame_count=saved['frame_count'])
    return result


def rebase_publication_report(raw, snapshot, episode, destination, *, path_map=None):
    """Bind verified private RGB to current parent metadata without editing proof.

    The original renderer report is retained byte-for-byte. A separate derived
    report changes only its dataset-info binding and copied video paths, after
    all capture metadata and immutable row/state hashes have been matched.
    """
    from g1_deferred_episode import validate_saved_episode, existing_episode_publication
    raw, snapshot, destination = map(lambda p: Path(p).resolve(), (raw, snapshot, destination))
    source = validate_saved_episode(raw, episode, path_map=path_map)
    private = validate_saved_episode(snapshot, episode, path_map=path_map)
    publication = existing_episode_publication(snapshot, episode, path_map=path_map, refresh_metadata=False)
    if publication is None:
        raise ValueError('Worker did not publish a verified complete episode')
    provenance = _read(snapshot / 'clone_provenance.json')
    current_protected = _protected_metadata(raw)
    private_protected = _protected_metadata(snapshot)
    if (current_protected != private_protected or
            _json_sha(current_protected) != provenance['protected_metadata_sha256']):
        raise ValueError('Protected raw metadata changed during parallel rendering')
    immutable = ('episode_index', 'manifest_sha256', 'sidecar_sha256', 'parquet_sha256',
                 'ordered_state_hashes_sha256', 'frame_count', 'fps', 'discarded', 'videos')
    for key in immutable:
        if source[key] != private[key]:
            raise ValueError('Worker raw evidence differs from parent: ' + key)
    report_path = Path(publication['source_report']).resolve()
    if not report_path.is_relative_to(snapshot) or _sha(report_path) != publication['render_report_sha256']:
        raise ValueError('Worker original render report changed or escapes its snapshot')
    original = _read(report_path)
    if (original.get('status') != 'complete' or original.get('physics_steps') != 0 or
            original.get('raw_info_sha256') != provenance['clone_raw_info_sha256'] or
            original.get('manifest_sha256') != source['manifest_sha256'] or
            float(original.get('fps', 0)) != source['fps'] or len(original.get('episodes', [])) != 1):
        raise ValueError('Worker original report binding is invalid')
    rendered = original['episodes'][0]
    for key in ('episode_index', 'frame_count', 'sidecar_sha256', 'parquet_sha256', 'ordered_state_hashes_sha256'):
        if rendered.get(key) != source[key]:
            raise ValueError('Worker original report raw binding mismatch: ' + key)
    if set(rendered['videos']) != set(source['videos']):
        raise ValueError('Worker original report camera set mismatch')
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copy2(report_path, destination / 'original_render_report.json')
    derived = copy.deepcopy(original)
    for camera, video in publication['videos'].items():
        origin = (snapshot / video['relative_path']).resolve()
        if not origin.is_relative_to(snapshot) or _sha(origin) != rendered['videos'][camera]['sha256']:
            raise ValueError('Worker report and published video disagree')
        relative = Path('videos') / (camera + '.mp4')
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(origin, target)
        if _sha(target) != video['sha256']:
            raise ValueError('Worker RGB copy SHA256 mismatch')
        derived['episodes'][0]['videos'][camera]['path'] = relative.as_posix()
    derived['raw_info_sha256'] = source['raw_info_sha256']
    derived['parallel_publication'] = {
        'schema_version': 1, 'original_report_sha256': _sha(report_path),
        'original_report_path': str(report_path), 'snapshot': str(snapshot),
        'original_raw_info_sha256': original['raw_info_sha256'],
        'parent_raw_info_sha256': source['raw_info_sha256'],
        'canonical_info_sha256': _json_sha(current_protected['info']),
        'protected_metadata_sha256': _json_sha(current_protected),
        'source_manifest_sha256': source['manifest_sha256'],
        'sidecar_sha256': source['sidecar_sha256'], 'parquet_sha256': source['parquet_sha256'],
        'ordered_state_hashes_sha256': source['ordered_state_hashes_sha256']}
    _atomic(destination / 'render_report.json', derived)
    return destination


def _worker_command(snapshot, episode, isaac_python=None, path_map=None):
    command = [sys.executable, str(Path(__file__).with_name('render_g1_deferred_dataset.py')),
               str(snapshot), '--episode', str(episode), '--in-place']
    if isaac_python is not None:
        command += ['--isaac-python', str(isaac_python)]
    if path_map is not None:
        command += ['--path-map', str(getattr(path_map, 'path', path_map))]
    return command


def _processes():
    result = {}
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            text = path.read_text()
            fields = text[text.rfind(')') + 2:].split()
            if fields[0] != 'Z':
                result[int(path.parent.name)] = {'ppid': int(fields[1]), 'pgid': int(fields[2]),
                                                'start_ticks': fields[19]}
        except (OSError, ValueError, IndexError):
            continue
    return result


def _capture_owned(job):
    table = _processes()
    owned = job['owned']
    root = table.get(job['process'].pid)
    if root and root['start_ticks'] == job['worker_start_ticks']:
        owned[job['process'].pid] = root
    changed = True
    while changed:
        changed = False
        for pid, item in table.items():
            parent = owned.get(item['ppid'])
            if (pid not in owned and parent is not None and
                    table.get(item['ppid'], {}).get('start_ticks') == parent['start_ticks']):
                owned[pid] = item
                changed = True


def _signal_identity(pid, identity, signum):
    current = _processes().get(pid)
    if current and current['start_ticks'] == identity['start_ticks']:
        try:
            os.kill(pid, signum)
        except ProcessLookupError:
            pass


def _stop_owned_jobs(jobs, grace_s=15.0):
    """Give the unchanged driver time to clean its separate Isaac session.

    Exact previously observed descendant identities provide a final fallback;
    no global simulation scan or unrelated process-group signal is used.
    """
    for job in jobs:
        _capture_owned(job)
        if job['process'].poll() is None:
            identity = job['owned'].get(job['process'].pid)
            if identity:
                _signal_identity(job['process'].pid, identity, signal.SIGTERM)
    deadline = time.monotonic() + max(12.0, grace_s)
    while time.monotonic() < deadline:
        for job in jobs:
            _capture_owned(job)
        table = _processes()
        if not any(table.get(pid, {}).get('start_ticks') == value['start_ticks']
                   for job in jobs for pid, value in job['owned'].items()):
            break
        time.sleep(0.1)
    for job in jobs:
        _capture_owned(job)
        for pid, value in job['owned'].items():
            _signal_identity(pid, value, signal.SIGTERM)
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if all(job['process'].poll() is not None for job in jobs):
            break
        time.sleep(0.05)
    for job in jobs:
        for pid, value in job['owned'].items():
            _signal_identity(pid, value, signal.SIGKILL)
        try:
            job['process'].wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
        job['log'].close()


def track_owned_tree(process, tracking=None):
    """Capture identities of one owned child's descendants, across sessions.

    Call immediately after Popen and periodically while it runs. The returned
    record is opaque and must remain associated with that same Popen object.
    """
    if tracking is None:
        identity = _processes().get(process.pid)
        tracking = {'process': process,
                    'worker_start_ticks': identity['start_ticks'] if identity else None,
                    'owned': {process.pid: identity} if identity else {}}
    if tracking.get('process') is not process:
        raise ValueError('Owned process tracking belongs to a different child')
    _capture_owned(tracking)
    return tracking


def stop_owned_tree(process, tracking=None, *, grace_s=15.0):
    """Terminate only an owned child's observed identity-checked process tree."""
    tracking = track_owned_tree(process, tracking)
    # Reuse batch cleanup without taking ownership of the caller's log file.
    class _NoLog:
        def close(self):
            pass
    _stop_owned_jobs([{**tracking, 'log': _NoLog()}], grace_s=grace_s)


def _batch_eligible(raw):
    from g1_deferred_autorender import process_identity
    info = _read(raw / 'meta/info.json')
    meta = _read(raw / 'meta/deferred_render.json')
    if meta.get('camera_mode') != 'deferred' or meta.get('sealed') is not True:
        raise ValueError('Batch rendering requires a sealed deferred collector dataset')
    collector = _read(raw / 'meta/scene_recording/source_link.json').get('collector', {})
    if (collector.get('pid') is not None and collector.get('proc_start_ticks') is not None and
            process_identity(collector['pid']) == str(collector['proc_start_ticks'])):
        raise ValueError('This dataset collector is still active')
    return info


def run_parallel(raw, episodes, *, workers=2, isaac_python=None, path_map=None, on_result=None):
    """Render selected saved episodes privately, then publish serially.

    Successful subprocess exit alone is insufficient: each private publication,
    original report, MP4, source manifest, and raw row/state binding is checked.
    All elapsed time includes copying, subprocess startup, and publication.
    """
    from g1_deferred_autorender import render_job_lock
    from g1_deferred_episode import (existing_episode_publication, publish_episode_rgb,
                                     validate_saved_episode, refresh_published_metadata)
    if workers not in (1, 2):
        raise ValueError('workers must be 1 or 2')
    raw = Path(raw).resolve()
    episodes = list(episodes)
    results, active, pending = [], [], []
    def emit(row):
        results.append(row)
        if on_result is not None:
            on_result(row)
    with render_job_lock(raw):
        info = _batch_eligible(raw)
        if len(set(episodes)) != len(episodes) or any(type(i) is not int or not 0 <= i < int(info['total_episodes']) for i in episodes):
            raise ValueError('Invalid parallel episode selection')
        # Direct API users receive the same all-selected preflight as the CLI:
        # a corrupt late episode must never start an earlier expensive worker.
        for index in episodes:
            validate_saved_episode(raw, index, path_map=path_map)
        refresh_published_metadata(raw)
        for index in episodes:
            previous = existing_episode_publication(raw, index, path_map=path_map, refresh_metadata=False)
            if previous:
                emit(dict(episode_index=index, status='complete', already_complete=True,
                          frame_count=previous['frame_count'], elapsed_s=0.0))
            else:
                pending.append(index)
        work_root = raw.with_name('.' + raw.name + '.parallel-render') / uuid.uuid4().hex
        last_heartbeat = time.monotonic()
        try:
            while pending or active:
                while pending and len(active) < workers:
                    index = pending.pop(0)
                    began = time.monotonic()
                    snapshot = work_root / f'episode_{index:06d}' / 'raw'
                    row = dict(episode_index=index, already_complete=False, snapshot_path=str(snapshot))
                    try:
                        cloned = clone_snapshot(raw, index, snapshot, path_map=path_map)
                        row['frame_count'] = cloned['frame_count']
                        log_path = snapshot.parent / 'worker.log'
                        log = log_path.open('w')
                        command = _worker_command(snapshot, index, isaac_python, path_map)
                        started = time.time()
                        try:
                            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                                       start_new_session=True)
                        except BaseException:
                            log.close()
                            raise
                        identity = _processes().get(process.pid)
                        if identity is None:
                            # A very short child may already have exited before
                            # its first sample; no PID is signalled without a
                            # subsequently proven identity.
                            identity = {'start_ticks': None, 'ppid': os.getpid(), 'pgid': process.pid}
                        row.update(worker_pid=process.pid, started_unix_s=started, worker_log=str(log_path))
                        print(f'并行渲染启动 episode {index:06d} | PID {process.pid} | '
                              f'日志：{log_path}', flush=True)
                        active.append(dict(process=process, worker_start_ticks=identity['start_ticks'],
                            owned={process.pid: identity}, log=log, row=row, began=began, snapshot=snapshot))
                    except Exception as exc:
                        row.update(status='failed', elapsed_s=time.monotonic()-began,
                                   completed_unix_s=time.time(), reason=f'{type(exc).__name__}: {exc}')
                        emit(row)
                for job in list(active):
                    _capture_owned(job)
                    code = job['process'].poll()
                    if code is None:
                        continue
                    job['log'].close()
                    row = job['row']
                    row.update(completed_unix_s=time.time(), worker_returncode=code)
                    try:
                        if code != 0:
                            _stop_owned_jobs([job])
                            raise RuntimeError(f'Private renderer exited {code}; log: {row["worker_log"]}')
                        original_record = existing_episode_publication(job['snapshot'], row['episode_index'],
                            path_map=path_map, refresh_metadata=False)
                        if original_record is None:
                            raise ValueError('Worker exited without a complete publication')
                        row['staging_path'] = str(Path(original_record['source_report']).parent)
                        publication_stage = job['snapshot'].parent / 'parent-publication'
                        rebase_publication_report(raw, job['snapshot'], row['episode_index'],
                                                  publication_stage, path_map=path_map)
                        published = publish_episode_rgb(raw, publication_stage, row['episode_index'], path_map=path_map)
                        row.update(status='complete', frame_count=published['frame_count'],
                                   publication_staging_path=str(publication_stage),
                                   original_render_report=str(Path(row['staging_path']) / 'render_report.json'),
                                   derived_render_report=str(publication_stage / 'render_report.json'))
                    except Exception as exc:
                        row.update(status='failed', reason=f'{type(exc).__name__}: {exc}')
                    row['elapsed_s'] = time.monotonic()-job['began']
                    active.remove(job)
                    emit(row)
                if active:
                    if time.monotonic() - last_heartbeat >= 10:
                        status = '；'.join(f'episode {job["row"]["episode_index"]:06d} '
                            f'PID {job["process"].pid} 已用 {time.monotonic()-job["began"]:.0f}s'
                            for job in active)
                        print(f'并行渲染进行中：{status}', flush=True)
                        last_heartbeat = time.monotonic()
                    time.sleep(0.1)
        except BaseException as exc:
            _stop_owned_jobs(active)
            for job in active:
                row = job['row']
                row.update(status='cancelled' if isinstance(exc, KeyboardInterrupt) else 'failed',
                           elapsed_s=time.monotonic()-job['began'], completed_unix_s=time.time(),
                           reason=f'{type(exc).__name__}: batch interrupted')
                emit(row)
            raise
    return results
