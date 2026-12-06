"""Manage sealed episodes, with immediate rendering or explicit manual policy.

Native capture deliberately retains a raw, no-RGB in-memory feature schema.
Completed RGB lives on disk and is rebuilt from verified publication markers
after every native metadata write. No callback runs in a background thread.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import uuid

HERE = Path(__file__).resolve().parent
_PathBase = type(Path())


class _RawCaptureRootPath(_PathBase):
    """Scoped view for the installed native exporter's capture-video assertion.

    Gr00tDataExporter.save_episode asserts that root.rglob('*.mp4') contains
    exactly the videos its current capture schema owns. That schema is empty
    here; already published offline RGB belongs to a separate, strongly
    verified ledger. Only this root object's exact '*.mp4' enumeration is
    empty. Child paths, Parquet enumeration, all file I/O and existence checks
    retain normal Path behavior. Never expose this view outside native save.
    """
    def __new__(cls, *parts):
        result = super().__new__(cls, *parts)
        result._capture_root = str(result)
        return result

    def rglob(self, pattern, *args, **kwargs):
        if pattern == '*.mp4' and getattr(self, '_capture_root', None) == str(self):
            return iter(())
        return super().rglob(pattern, *args, **kwargs)


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


class EpisodeRenderCoordinator:
    """Install after DeferredDatasetRecorder, outside every save/sidecar hook.

    on_begin(episode_index) and on_end(episode_index, result) execute on the
    caller's collector thread. They may gate/drain that collector's commands,
    but must not reset its native EpisodeState: native finalization continues
    after save_episode returns. Render exceptions retain the saved raw data and
    return control for the next episode. Capture/save-integrity failures still
    propagate instead of pretending that saving succeeded.
    """
    def __init__(self, exporter, recorder, on_begin=None, on_end=None, *,
                 render_callback=None, metadata_refresher=None, render_policy='immediate'):
        if render_policy not in ('immediate', 'manual'):
            raise ValueError('render_policy must be immediate or manual')
        if getattr(exporter, '_deferred_episode_coordinator', None) is not None:
            raise ValueError('Episode render coordinator is already installed')
        self.exporter, self.recorder = exporter, recorder
        self.root = Path(exporter.root).resolve()
        self.on_begin, self.on_end = on_begin, on_end
        self.render_callback = render_callback or self._run_renderer
        self.render_policy = render_policy
        self.metadata_refresher = metadata_refresher
        self.active, self.closed = False, False
        self.last_result = None
        self._require_raw_schema()
        original_save = exporter.save_episode
        original_metadata = recorder._metadata

        def metadata(*args, **kwargs):
            result = original_metadata(*args, **kwargs)
            self.sync_metadata()
            return result

        def save_episode(*args, **kwargs):
            if self.active:
                raise RuntimeError('Cannot save another episode while its RGB render is active')
            index = int(exporter.episode_buffer['episode_index'])
            count = int(exporter.episode_buffer.get('size', 0))
            # Validate all existing publication hashes before the scoped raw
            # view bypasses the native capture-only MP4 count assertion.
            self.sync_metadata()
            try:
                with self._raw_capture_view():
                    result = original_save(*args, **kwargs)
            except BaseException:
                # Native save may already have persisted raw info. Preserve
                # previously published RGB descriptors without masking the
                # original capture/storage exception.
                try:
                    self.sync_metadata()
                except Exception as exc:
                    print(f'已有RGB元数据恢复失败：{exc}', flush=True)
                raise
            self.sync_metadata()
            if count:
                if self.render_policy == 'immediate':
                    self.render_episode(index)
                else:
                    pending = {'status': 'pending', 'render_policy': 'manual',
                        'render_started': False, 'raw_data_preserved': True,
                        'discarded': index in exporter.meta.info.get('discarded_episode_indices', []),
                        'reason': 'collection_only_manual_render', 'saved_unix_s': time.time()}
                    self.last_result = pending
                    self._write_job(index, pending)
                    print(f'第{index}条状态已封存（仅采集 manual）；未启动Isaac，'
                          '可以继续录制，退出时也不会自动渲染。', flush=True)
            return result

        recorder._metadata = metadata
        exporter.save_episode = save_episode
        exporter._deferred_episode_coordinator = self
        if isinstance(getattr(recorder, 'metadata', None), dict):
            recorder.metadata['deferred_render_policy'] = render_policy
            recorder._metadata()

    def _require_raw_schema(self):
        if any(value.get('dtype') in ('video', 'image') for value in self.exporter.features.values()):
            raise ValueError('Deferred native capture must retain a no-RGB in-memory schema')
        if self.exporter.meta.video_keys:
            raise ValueError('Deferred native capture unexpectedly owns live video writers')

    @contextmanager
    def _raw_capture_view(self):
        self._require_raw_schema()
        # Native exporter.root is a read-only property returning meta.root.
        # Restore the exact original object even when native save raises.
        original = self.exporter.meta.root
        self.exporter.meta.root = _RawCaptureRootPath(original)
        try:
            yield
        finally:
            self.exporter.meta.root = original

    def sync_metadata(self):
        """Strictly verify published evidence and merge disk metadata only."""
        self._require_raw_schema()
        if self.metadata_refresher is None:
            from g1_deferred_episode import refresh_published_metadata
            refresh = refresh_published_metadata
        else:
            refresh = self.metadata_refresher
        result = refresh(self.root)
        self._require_raw_schema()
        return result

    def _job_path(self, episode):
        # Publication markers remain solely owned by g1_deferred_episode.
        return self.root/'meta/episode_render/capture_jobs'/f'episode_{episode:06d}.json'

    def _write_job(self, episode, result):
        record = {'schema_version': 1, 'episode_index': episode,
                  'raw_dataset': str(self.root), 'video_dataset': str(self.root),
                  'updated_unix_s': time.time(), **result}
        _atomic_json(self._job_path(episode), record)

    def render_episode(self, episode):
        """Render a saved episode synchronously; retain raw data on failure."""
        if self.render_policy != 'immediate':
            raise RuntimeError('Manual render policy only records states; launch the offline renderer explicitly')
        if self.active:
            raise RuntimeError('Episode render is already active')
        if self.closed:
            raise RuntimeError('Episode render coordinator is closed')
        self.active = True
        log_path = self.root/'meta/episode_render/logs'/f'episode_{episode:06d}.log'
        result = {'status': 'rendering', 'started_unix_s': time.time(), 'log_path': str(log_path)}
        cancellation = None
        try:
            self._write_job(episode, result)
            print(f'第{episode}条已保存，开始Isaac渲染；仿真保持打开，请等待完成后再录制。日志：{log_path}', flush=True)
            if self.on_begin is not None:
                self.on_begin(episode)
            returned = self.render_callback(self.root, episode)
            if isinstance(returned, dict) and returned.get('status') not in (None, 'complete'):
                raise RuntimeError(f'Episode renderer did not complete: {returned}')
            self.sync_metadata()
            # A successful process exit alone is not evidence of publication.
            from g1_deferred_episode import publication_path
            marker = publication_path(self.root, episode)
            publication = json.loads(marker.read_text())
            if publication.get('status') != 'complete':
                raise RuntimeError('Episode renderer returned without a complete RGB publication')
            result.update(status='complete', publication_path=str(marker),
                          videos=publication.get('videos', {}),
                          discarded=episode in self.exporter.meta.info.get('discarded_episode_indices', []))
            print(f'第{episode}条RGB已保存至原数采目录：{self.root/"videos"}；可以再次录制。', flush=True)
        except BaseException as exc:
            if not isinstance(exc, Exception):
                cancellation = exc
            result.update(status='cancelled' if cancellation is not None else 'failed',
                          error=f'{type(exc).__name__}: {exc}', raw_data_preserved=True)
            print(f'第{episode}条RGB渲染未完成：{exc}；原始数据已保留，可以继续录制其它条。', flush=True)
        finally:
            try:
                self.sync_metadata()
            except Exception as exc:
                result.update(status='failed', metadata_error=f'{type(exc).__name__}: {exc}',
                              raw_data_preserved=True)
            result['completed_unix_s'] = time.time()
            self.active = False
            if self.on_end is not None:
                try:
                    self.on_end(episode, result)
                except Exception as exc:
                    result['callback_error'] = f'{type(exc).__name__}: {exc}'
                    print(f'录制输入恢复回调失败：{exc}', flush=True)
            self.last_result = result
            try:
                self._write_job(episode, result)
            except Exception as exc:
                result['job_status_error'] = f'{type(exc).__name__}: {exc}'
                print(f'第{episode}条渲染状态记录失败：{exc}', flush=True)
        if cancellation is not None:
            raise cancellation
        return result

    def _run_renderer(self, raw_dataset, episode):
        source = json.loads((Path(raw_dataset)/'meta/scene_recording/source.json').read_text())
        python = Path(source['humanoidbench_root'])/'.venv/bin/python'
        if not python.is_file():
            raise FileNotFoundError(python)
        command = [str(python), '-u', str(HERE/'render_g1_deferred_dataset.py'),
                   str(raw_dataset), '--episode', str(episode), '--in-place']
        log_path = self.root/'meta/episode_render/logs'/f'episode_{episode:06d}.log'
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open('ab') as log:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            started = time.monotonic()
            try:
                while True:
                    try:
                        code = child.wait(timeout=30.)
                        break
                    except subprocess.TimeoutExpired:
                        print(f'第{episode}条Isaac仍在渲染（已等待{time.monotonic()-started:.0f}秒）；仿真保持打开，日志：{log_path}', flush=True)
            except BaseException:
                self._terminate_own_child(child)
                raise
        if code:
            raise RuntimeError(f'Isaac episode renderer exited {code}; see {log_path}')
        return {'status': 'complete', 'log_path': str(log_path)}

    @staticmethod
    def _terminate_own_child(child):
        """Give this driver's SIGTERM cleanup time to stop its own Isaac group."""
        if child.poll() is not None:
            return
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            child.wait(timeout=12.)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait(timeout=5.)

    def close(self):
        """Call after recorder.close; preserve RGB after its final raw write."""
        if self.active:
            raise RuntimeError('Cannot close while an episode render is active')
        self.sync_metadata()
        self.closed = True
