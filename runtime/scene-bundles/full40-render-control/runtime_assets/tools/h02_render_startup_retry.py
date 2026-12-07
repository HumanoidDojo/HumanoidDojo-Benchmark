"""Opt-in, fail-closed retries for two observed pre-startup Isaac SIGABRTs.

This module does not launch anything on import and does not alter render markers,
staging directories, source validation, or publication. The caller must rebuild
and validate its command inside ``run_attempt`` on every invocation.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import time


MIN_MEM_AVAILABLE_BYTES = 8 * 1024 ** 3
_ABORT_REASON = re.compile(
    r"^CalledProcessError: .+ died with <Signals\.SIGABRT: 6>\.$", re.DOTALL)


def _identity(path):
    stat = path.lstat()
    return dict(path=str(path), device=stat.st_dev, inode=stat.st_ino,
                size_bytes=stat.st_size,
                mtime_ns=stat.st_mtime_ns, ctime_ns=stat.st_ctime_ns)


def _read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def classify_startup_abort(batch, episode, attempt_started_ns):
    """Return ``{'retryable': bool, 'evidence': dict}`` without changing files.

    Only fresh, correctly bound failed-stage evidence with an exact native
    SIGABRT startup signature is eligible. Any RGB progress, startup completion,
    render report, encoder output, publication, stale/missing/ambiguous evidence
    rejects retry. A symlink spelling of the dataset is canonicalized normally;
    marker/staging evidence itself must not be symlinks. The runner additionally
    snapshots pre-existing directories, since timestamps alone do not prove a
    new directory was created by this attempt.
    """
    evidence = dict(episode_index=episode, attempt_started_ns=attempt_started_ns)

    def reject(reason):
        evidence['decision'] = reason
        return dict(retryable=False, evidence=evidence)

    try:
        if (isinstance(episode, bool) or not isinstance(episode, int) or episode < 0
                or isinstance(attempt_started_ns, bool)
                or not isinstance(attempt_started_ns, int) or attempt_started_ns <= 0):
            return reject('invalid_attempt_identity')
        raw = Path(batch).resolve(strict=True)
        evidence['batch'] = str(raw)
        marker = raw / 'meta/episode_render' / f'episode_{episode:06d}.json'
        if marker.is_symlink() or not marker.is_file():
            return reject('missing_or_symlink_marker')
        marker_bytes = marker.read_bytes()
        record = json.loads(marker_bytes)
        evidence.update(marker=_identity(marker), marker_status=record.get('status'),
                        marker_sha256=hashlib.sha256(marker_bytes).hexdigest(),
                        failure_reason=record.get('reason'))
        if record.get('status') != 'failed':
            return reject('marker_not_failed')
        if (type(record.get('episode_index')) is not int
                or record['episode_index'] != episode
                or Path(record.get('raw_dataset', '')).resolve() != raw):
            return reject('marker_episode_or_dataset_mismatch')
        if not _ABORT_REASON.fullmatch(str(record.get('reason', ''))):
            return reject('not_exact_sigabrt_6')
        staging_spelling = Path(record.get('staging', ''))
        if staging_spelling.is_symlink():
            return reject('symlink_staging')
        stage = staging_spelling.resolve(strict=True)
        if (stage.parent != raw / '.deferred_render'
                or not re.fullmatch(rf'episode_{episode:06d}-[0-9a-f]{{8}}', stage.name)
                or not stage.is_dir()):
            return reject('staging_not_owned_episode_directory')
        evidence['staging'] = _identity(stage)
        plan_path, log_path = stage / 'render_plan.json', stage / 'isaac.log'
        for name, path in (('plan', plan_path), ('log', log_path)):
            if path.is_symlink() or not path.is_file():
                return reject('missing_or_symlink_' + name)
            evidence[name] = _identity(path)
        for name in ('marker', 'staging', 'plan', 'log'):
            identity = evidence[name]
            if identity['ctime_ns'] < attempt_started_ns:
                return reject('stale_' + name)
            if name != 'staging' and identity['mtime_ns'] < attempt_started_ns:
                return reject('stale_contents_' + name)
        plan = _read_json(plan_path)
        episodes = plan.get('episodes', [])
        created = plan.get('created_unix_s')
        if (not plan.get('episode_mode') or plan.get('recording_scope') != 'sealed_episode'
                or Path(plan.get('raw_dataset', '')).resolve() != raw
                or Path(plan.get('staging', '')).resolve() != stage
                or len(episodes) != 1 or type(episodes[0].get('episode_index')) is not int
                or episodes[0]['episode_index'] != episode
                or not isinstance(created, (int, float)) or not math.isfinite(created)
                or int(created * 1_000_000_000) < attempt_started_ns):
            return reject('plan_identity_or_creation_mismatch')
        if (stage / 'render_report.json').exists():
            return reject('render_report_exists')
        # Even an empty encoder output means the attempt passed the startup-only
        # boundary. Never delete or reuse any of these artifacts.
        artifacts = [str(path.relative_to(stage)) for path in stage.rglob('*')
                     if (path.name.lower().startswith('ffmpeg')
                         or path.suffix.lower() in {'.mp4', '.mkv', '.avi', '.webm'}
                         or path.name == 'videos')]
        if artifacts:
            evidence['render_artifacts'] = artifacts
            return reject('render_or_encoder_artifacts_exist')
        videos = episodes[0].get('videos')
        if not isinstance(videos, dict) or not videos:
            return reject('missing_plan_video_bindings')
        for relative in videos.values():
            target = (raw / relative).resolve()
            if not target.is_relative_to(raw):
                return reject('publication_path_escapes_dataset')
            if target.exists():
                evidence['existing_publication'] = str(target)
                return reject('published_video_exists')
        log = log_path.read_bytes()
        evidence['log_sha256'] = hashlib.sha256(log).hexdigest()
        evidence['offline_rgb_seen'] = b'OFFLINE_RGB' in log
        evidence['startup_complete_seen'] = b'Simulation App Startup Complete' in log
        if evidence['offline_rgb_seen']:
            return reject('offline_rgb_seen')
        if evidence['startup_complete_seen']:
            return reject('startup_already_complete')
        text = log.decode('utf-8', errors='replace')
        if 'Traceback (most recent call last)' in text:
            return reject('python_traceback_seen')
        if not re.search(r'libomniclient[^\r\n]*FileThread', text):
            return reject('missing_libomniclient_filethread')
        if 'std::system_error' in text and 'Invalid argument' in text:
            signature = 'std_system_error_invalid_argument'
        elif 'LLVM ERROR: out of memory' in text:
            signature = 'llvm_out_of_memory'
        else:
            return reject('unrecognized_native_startup_signature')
        # The live job is single-worker, but also refuse evidence changed while
        # classifying rather than attributing a newer marker to this attempt.
        if marker.read_bytes() != marker_bytes or _identity(log_path) != evidence['log']:
            return reject('evidence_changed_during_classification')
        evidence.update(decision='eligible_native_startup_abort', signature=signature)
        return dict(retryable=True, evidence=evidence)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        evidence['error'] = f'{type(exc).__name__}: {exc}'
        return reject('missing_or_invalid_evidence')


def mem_available_bytes():
    """Read MemAvailable, not MemFree; failures propagate to fail-closed gate."""
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            fields = line.split()
            if len(fields) != 3 or fields[2] != 'kB':
                raise ValueError('Unexpected MemAvailable format')
            return int(fields[1]) * 1024
    raise ValueError('MemAvailable is unavailable')


def run_with_startup_retry(run_attempt, batch, episode, *, max_retries=0,
                           backoff_s=3.0, resource_probe=None, on_attempt=None,
                           sleep_fn=time.sleep):
    """Run a callback at most three times, with opt-in startup-only retries.

    Return the last ``CompletedProcess`` unchanged (or re-raise its original
    ``CalledProcessError`` for callbacks using ``check=True``). Other exceptions
    propagate without retry. ``on_attempt(event_dict)`` can persist JSONL audit
    events and must not swallow write errors. No prior staging/log is changed.
    ``resource_probe()`` returns MemAvailable **bytes**; minimum is 8 GiB.
    """
    if type(max_retries) is not int or not 0 <= max_retries <= 2:
        raise ValueError('max_retries must be 0, 1, or 2')
    if not isinstance(backoff_s, (int, float)) or not math.isfinite(backoff_s) or backoff_s < 3:
        raise ValueError('backoff_s must be at least 3 seconds')
    raw = Path(batch).resolve(strict=True)
    probe = resource_probe or mem_available_bytes

    def emit(event, identity, **details):
        if on_attempt is not None:
            on_attempt(dict(event=event, **identity, **details))

    for attempt in range(1, max_retries + 2):
        started = time.time_ns()
        identity = dict(batch=str(raw), episode_index=episode, attempt=attempt,
                        attempt_started_ns=started, max_retries=max_retries)
        # Directory-name snapshot establishes new staging ownership, separately
        # from the classifier's auxiliary freshness timestamps.
        previous = {str(p.resolve()) for p in (raw / '.deferred_render').glob('*')}
        emit('attempt_started', identity)
        failure = None
        try:
            result = run_attempt()
        except subprocess.CalledProcessError as exc:
            failure, result = exc, exc
        emit('attempt_finished', identity, returncode=result.returncode)
        if result.returncode == 0:
            return result
        if attempt > max_retries:
            emit('retry_not_scheduled', identity, reason='retry_limit_or_disabled')
            if failure is not None:
                raise failure
            return result
        classification = classify_startup_abort(raw, episode, started)
        evidence = classification['evidence']
        stage = evidence.get('staging', {}).get('path')
        if stage in previous:
            classification['retryable'] = False
            evidence['decision'] = 'staging_existed_before_attempt'
        emit('attempt_classified', identity, **classification)
        if classification['retryable']:
            try:
                available = probe()
                resource_ok = (type(available) is int and available >= MIN_MEM_AVAILABLE_BYTES)
                resource_error = None
            except Exception as exc:
                available, resource_ok = None, False
                resource_error = f'{type(exc).__name__}: {exc}'
            emit('resource_checked', identity, mem_available_bytes=available,
                 minimum_mem_available_bytes=MIN_MEM_AVAILABLE_BYTES,
                 resource_ok=resource_ok, error=resource_error)
            if resource_ok:
                emit('retry_scheduled', identity, backoff_s=backoff_s,
                     failed_staging=stage, next_attempt=attempt + 1)
                sleep_fn(backoff_s)
                continue
        emit('retry_not_scheduled', identity, reason=(
            'insufficient_or_unknown_memory' if classification['retryable']
            else evidence['decision']))
        if failure is not None:
            raise failure
        return result
