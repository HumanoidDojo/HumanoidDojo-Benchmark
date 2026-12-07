"""Verified scene-state sidecars and offline RGB assembly for LeRobot v2.1.

Online collection declares no RGB features. A bounded asynchronous writer saves
only snapshots bound to successfully appended rows; missing state is an explicit
incomplete capture. Offline assembly copies verified MP4 files without encoding
and publishes a new dataset atomically. The original raw dataset is untouched.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import shutil
import subprocess
import threading
import time
import uuid

import numpy as np

SCENE_FEATURES = {
    'observation.scene.sequence': {'dtype': 'int64', 'shape': (1,), 'names': None},
    'observation.scene.sim_time_s': {'dtype': 'float64', 'shape': (1,), 'names': None},
    'observation.scene.source_unix_s': {'dtype': 'float64', 'shape': (1,), 'names': None},
}


class DeferredDatasetError(RuntimeError):
    pass


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def _json_lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def _data_path(info, episode):
    return info.get('data_path', 'data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet').format(
        episode_chunk=episode // int(info.get('chunks_size', 1000)), episode_index=episode)


def _video_path(info, episode, key):
    return info.get('video_path', 'videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4').format(
        episode_chunk=episode // int(info.get('chunks_size', 1000)), episode_index=episode, video_key=key)


class DeferredDatasetRecorder:
    """One collector's raw recording. Disk writes occur on a separate thread.

    observe_packet() selects a candidate; prepare() verifies it for this row.
    The wrapped add_frame() records it only after a successful native append.
    Original reset/save/discard hooks still own episode lifecycle decisions.
    """
    def __init__(self, exporter, *, expected_video_features, expected_video_modality,
                 max_state_age_s=.1, clock=time.time, queue_size=512):
        self.exporter, self.root = exporter, Path(exporter.meta.root)
        self.clock, self.max_state_age_s = clock, float(max_state_age_s)
        self.candidate = self.prepared = None
        self.manifest_sha256 = None
        self.appearance_manifest = None
        self.episode_appearances = {}
        self.episodes, self.rejections, self.last_sequences = {}, {}, {}
        self.error = None
        self.closed = False
        self.jobs = queue.Queue(maxsize=queue_size)
        self.worker = threading.Thread(target=self._write_loop, name='deferred-scene-state', daemon=True)
        self.worker.start()
        self.metadata = {'schema_version': 1, 'camera_mode': 'deferred', 'status': 'recording',
            'sealed': False, 'rgb_available': False, 'created_unix_s': self.clock(),
            'camera_timestamp_semantics': 'planned RGB scene source time; actual offline render wall time is in render_report.json',
            'max_state_age_s': self.max_state_age_s, 'expected_video_features': copy.deepcopy(expected_video_features),
            'expected_video_modality': copy.deepcopy(expected_video_modality),
            'expected_camera_names': [k.rsplit('.', 1)[-1] for k in expected_video_features],
            'episodes': {}, 'errors': []}
        self._metadata()
        self._install_hooks()

    def _metadata(self):
        self.metadata['episodes'] = copy.deepcopy(self.episodes)
        if self.error:
            self.metadata['status'] = 'failed'
            if self.error not in self.metadata['errors']:
                self.metadata['errors'].append(self.error)
        atomic_json(self.root/'meta/deferred_render.json', self.metadata)

    def _write_loop(self):
        streams = {}
        try:
            while True:
                kind, value = self.jobs.get()
                try:
                    if kind == 'close':
                        for stream in streams.values(): stream.flush()
                        value.set()
                        return
                    if kind == 'flush':
                        for stream in streams.values(): stream.flush()
                        value.set()
                        continue
                    episode, row = value
                    if episode not in streams:
                        path = self.root/'scene_state'/f'episode_{episode:06d}.jsonl'
                        path.parent.mkdir(parents=True, exist_ok=True)
                        streams[episode] = path.open('x', encoding='utf-8')
                    streams[episode].write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                except Exception as exc:
                    self.error = f'Scene-state writer: {type(exc).__name__}: {exc}'
                    if kind in ('flush', 'close'): value.set()
                finally:
                    self.jobs.task_done()
        finally:
            for stream in streams.values(): stream.close()

    def _barrier(self, close=False):
        done = threading.Event()
        self.jobs.put(('close' if close else 'flush', done), timeout=2.)
        if not done.wait(10.):
            raise DeferredDatasetError('Scene-state writer did not flush within 10 seconds')
        if self.error:
            raise DeferredDatasetError(self.error)

    def observe_packet(self, packet):
        self.candidate = packet.get('scene_snapshot')
        if not self.candidate:
            return
        snapshot = self.candidate
        digest = snapshot.get('manifest_sha256')
        if self.manifest_sha256 == digest:
            return
        if self.manifest_sha256 is not None:
            self.error = 'Scene recording manifest changed inside one raw dataset'
            return
        try:
            from g1_scene_recording import load_manifest
            path = Path(snapshot['manifest_path'])
            raw = path.read_bytes()
            if len(raw) > 8 * 1024 * 1024 or hashlib.sha256(raw).hexdigest() != digest:
                raise DeferredDatasetError('Producer scene manifest SHA256 mismatch')
            manifest = load_manifest(path, expected_sha256=digest, verify_files=False)
            folder = self.root/'meta/scene_recording'
            folder.mkdir(parents=True, exist_ok=True)
            (folder/'source.json').write_bytes(raw)
            atomic_json(folder/'source_link.json', {'manifest_path': str(path), 'manifest_sha256': digest,
                         'dataset_manifest_path': 'meta/scene_recording/source.json',
                         'collector': {'pid': os.getpid(), 'proc_start_ticks':
                            Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]}})
            if manifest.get('camera_metadata'):
                atomic_json(self.root/'meta/cameras.json', manifest['camera_metadata'])
            self.manifest_sha256 = digest
            self.appearance_manifest = manifest
            self.metadata['manifest_sha256'] = digest
            self._metadata()
        except Exception as exc:
            self.error = f'Producer manifest unavailable: {type(exc).__name__}: {exc}'

    def prepare(self, epoch, episode, frame_index):
        self.prepared = None
        try:
            if self.error:
                raise DeferredDatasetError(self.error)
            snapshot = self.candidate
            if not isinstance(snapshot, dict):
                raise DeferredDatasetError('Missing scene snapshot')
            if snapshot.get('schema_version') != 1 or snapshot.get('epoch') != epoch:
                raise DeferredDatasetError('Scene snapshot epoch/schema mismatch')
            age = self.clock()-float(snapshot['source_unix_s'])
            if not math.isfinite(age) or not 0 <= age <= self.max_state_age_s:
                raise DeferredDatasetError(f'Scene snapshot source age {age:.6f}s exceeds bound')
            if not self.manifest_sha256 or snapshot['manifest_sha256'] != self.manifest_sha256:
                raise DeferredDatasetError('Scene snapshot manifest not verified')
            from g1_scene_recording import decode_scene_snapshot
            decode_scene_snapshot(snapshot)
            from appearance_randomization import snapshot_profile
            if self.appearance_manifest is not None:
                profile = snapshot_profile(self.appearance_manifest, snapshot)
                previous_profile = self.episode_appearances.get(int(episode))
                if previous_profile is not None and previous_profile != profile:
                    raise DeferredDatasetError('Appearance changed inside one recording episode')
            seq = snapshot['sequence']
            if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
                raise DeferredDatasetError('Invalid scene sequence')
            previous = self.last_sequences.get(episode)
            if previous and (previous[0] != epoch or seq < previous[1] or float(snapshot['sim_time']) < previous[2]):
                raise DeferredDatasetError('Scene snapshot order/epoch moved backwards')
            self.prepared = {'episode': int(episode), 'frame_index': int(frame_index),
                             'snapshot': copy.deepcopy(snapshot),
                             'duplicate_sequence': bool(previous and previous[1] == seq)}
            return True
        except Exception as exc:
            reason = f'{type(exc).__name__}: {exc}'
            row = self.rejections.setdefault(int(episode), {'count': 0, 'first_reason': reason, 'last_reason': reason})
            row['count'] += 1
            row['last_reason'] = reason
            return False

    def _install_hooks(self):
        original_add, original_save = self.exporter.add_frame, self.exporter.save_episode
        def add_frame(frame, *args, **kwargs):
            prepared = self.prepared
            episode = int(self.exporter.episode_buffer['episode_index'])
            index = int(self.exporter.episode_buffer.get('size', 0))
            if not prepared or prepared['episode'] != episode or prepared['frame_index'] != index:
                raise DeferredDatasetError('Native append has no matching verified scene snapshot')
            snapshot = prepared['snapshot']
            frame = dict(frame)
            frame.update({'observation.scene.sequence': np.array([snapshot['sequence']], dtype=np.int64),
                          'observation.scene.sim_time_s': np.array([snapshot['sim_time']], dtype=np.float64),
                          'observation.scene.source_unix_s': np.array([snapshot['source_unix_s']], dtype=np.float64)})
            for name in ('camera', *self.metadata['expected_camera_names']):
                key = f'observation.capture.{name}_capture_unix_s'
                if key in self.exporter.features:
                    frame[key] = np.array([snapshot['source_unix_s']], dtype=np.float64)
            result = original_add(frame, *args, **kwargs)
            if int(self.exporter.episode_buffer.get('size', 0)) == index+1:
                row = {k: v for k, v in prepared.items() if k != 'episode'}
                try:
                    self.jobs.put_nowait(('row', (episode, row)))
                except queue.Full as exc:
                    self.error = 'Scene-state queue overflow; raw capture is incomplete'
                    raise DeferredDatasetError(self.error) from exc
                self.last_sequences[episode] = (snapshot['epoch'], snapshot['sequence'], float(snapshot['sim_time']))
                if self.appearance_manifest is not None:
                    from appearance_randomization import snapshot_profile
                    self.episode_appearances[episode] = snapshot_profile(self.appearance_manifest, snapshot)
            self.prepared = None
            return result
        def save_episode(*args, **kwargs):
            episode = int(self.exporter.episode_buffer['episode_index'])
            count = int(self.exporter.episode_buffer.get('size', 0))
            result = original_save(*args, **kwargs)
            try:
                self._barrier()
                rows = _json_lines(self.root/'scene_state'/f'episode_{episode:06d}.jsonl') if count else []
                import pyarrow.parquet as pq
                info = self.exporter.meta.info
                parquet_count = pq.read_metadata(self.root/_data_path(info, episode)).num_rows
                rejected = copy.deepcopy(self.rejections.get(episode, {'count': 0}))
                complete = len(rows) == count == parquet_count
                self.episodes[str(episode)] = {'episode_index': episode, 'frame_count': count,
                    'sidecar_rows': len(rows), 'parquet_rows': parquet_count,
                    'complete': complete, 'quality_complete': not rejected['count'], 'rejected_samples': rejected,
                    'duplicate_sequence_count': sum(r['duplicate_sequence'] for r in rows),
                    'discarded': episode in info.get('discarded_episode_indices', []),
                    'sidecar_sha256': sha256(self.root/'scene_state'/f'episode_{episode:06d}.jsonl')}
                if episode in self.episode_appearances:
                    self.episodes[str(episode)]['appearance_profile'] = self.episode_appearances[episode]
                if not complete:
                    self.error = f'Episode {episode} has appended rows without matching scene states'
                self._metadata()
            except Exception as exc:
                self.error = f'Episode {episode} scene-state seal failed: {type(exc).__name__}: {exc}'
                self._metadata()
                raise
            return result
        self.exporter.add_frame, self.exporter.save_episode = add_frame, save_episode

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self._barrier(close=True)
            self.worker.join(timeout=1.)
        except Exception as exc:
            self.error = f'Deferred writer close failed: {type(exc).__name__}: {exc}'
        self.metadata['quality_complete'] = not any(v['count'] for v in self.rejections.values())
        self.metadata['sampling_gaps'] = copy.deepcopy(self.rejections)
        self.metadata.update(sealed=True, sealed_unix_s=self.clock(), status='pending' if not self.error else 'failed')
        self._metadata()


def validate_raw_dataset(raw_dataset, require_sealed=True):
    """Validate raw evidence without running physics or any renderer."""
    import pyarrow.parquet as pq
    raw = Path(raw_dataset).resolve()
    meta = json.loads((raw/'meta/deferred_render.json').read_text())
    info = json.loads((raw/'meta/info.json').read_text())
    if meta.get('camera_mode') != 'deferred' or meta.get('rgb_available') is not False:
        raise DeferredDatasetError('Not an unrendered deferred-RGB dataset')
    if require_sealed and (not meta.get('sealed') or meta.get('status') != 'pending'):
        raise DeferredDatasetError('Raw recording is not sealed and ready for rendering')
    if any(f.get('dtype') in ('video', 'image') for f in info['features'].values()):
        raise DeferredDatasetError('Raw dataset unexpectedly declares RGB')
    from g1_scene_recording import load_manifest, decode_scene_snapshot
    manifest = load_manifest(raw/'meta/scene_recording/source.json',
                             expected_sha256=meta['manifest_sha256'], verify_files=True)
    episodes = _json_lines(raw/'meta/episodes.jsonl')
    if len(episodes) != info['total_episodes']:
        raise DeferredDatasetError('Episode metadata count mismatch')
    report = {'raw_dataset': str(raw), 'raw_info_sha256': sha256(raw/'meta/info.json'),
              'fps': info['fps'], 'manifest': manifest, 'episodes': [], 'metadata': meta}
    total = 0
    for ep in episodes:
        episode, count = int(ep['episode_index']), int(ep['length'])
        sidecar = raw/'scene_state'/f'episode_{episode:06d}.jsonl'
        rows = _json_lines(sidecar)
        table = pq.read_table(raw/_data_path(info, episode))
        sealed = meta['episodes'].get(str(episode), {})
        if len(rows) != count or table.num_rows != count or not sealed.get('complete'):
            raise DeferredDatasetError(f'Episode {episode} row/sidecar seal mismatch')
        if sealed.get('sidecar_sha256') != sha256(sidecar):
            raise DeferredDatasetError('Sealed scene-state file SHA256 mismatch')
        from appearance_randomization import snapshot_profile
        previous = None
        appearance = None
        for index, row in enumerate(rows):
            s = row['snapshot']
            decode_scene_snapshot(s)
            selected = snapshot_profile(manifest, s)
            if appearance is not None and selected != appearance:
                raise DeferredDatasetError('Appearance changed inside one saved episode')
            appearance = selected
            if row['frame_index'] != index or s['manifest_sha256'] != meta['manifest_sha256']:
                raise DeferredDatasetError('Scene-state frame/manifest mismatch')
            if previous and (s['epoch'] != previous['epoch'] or s['sequence'] < previous['sequence']):
                raise DeferredDatasetError('Scene-state epoch/order mismatch')
            for key, value in (('observation.scene.sequence', s['sequence']),
                               ('observation.scene.sim_time_s', s['sim_time']),
                               ('observation.scene.source_unix_s', s['source_unix_s'])):
                item = table[key][index].as_py()
                if isinstance(item, list): item = item[0]
                if item != value:
                    raise DeferredDatasetError(f'Parquet and scene state disagree: {key}')
            previous = s
        total += count
        report['episodes'].append({'episode_index': episode, 'frame_count': count,
            'sidecar_path': str(sidecar), 'sidecar_sha256': sha256(sidecar),
            'discarded': episode in info.get('discarded_episode_indices', [])})
    if total != info['total_frames']:
        raise DeferredDatasetError('Raw total_frames mismatch')
    report['total_frames'] = total
    return report


def copy_verified_mp4(source, destination, *, frame_count, fps, width, height):
    """Decode/probe once for integrity, then copy bytes; never re-encode."""
    source, destination = Path(source), Path(destination)
    result = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,avg_frame_rate,nb_read_frames,codec_name', '-of', 'json', str(source)],
        capture_output=True, text=True, timeout=600)
    if result.returncode or result.stderr.strip():
        raise DeferredDatasetError('Offline MP4 failed decode/probe: '+result.stderr[:1000])
    streams = json.loads(result.stdout)['streams']
    if len(streams) != 1:
        raise DeferredDatasetError('Expected exactly one video stream')
    stream = streams[0]
    numerator, denominator = map(float, stream['avg_frame_rate'].split('/'))
    if (int(stream['nb_read_frames']) != frame_count or stream['width'] != width or
            stream['height'] != height or not math.isclose(numerator/denominator, fps, abs_tol=1e-6)):
        raise DeferredDatasetError('Offline MP4 frame count/rate/dimensions mismatch')
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    return {'sha256': sha256(destination), 'frame_count': frame_count, 'fps': fps,
            'width': width, 'height': height, 'codec': stream['codec_name']}


def assemble_deferred_dataset(raw_dataset, rendered_dir, output_dir):
    """Atomically publish a separate RGB dataset from verified raw rows/videos.

    LeRobot v2.1 intentionally omits video features from Parquet/HF columns.
    Therefore unchanged raw Parquet bytes are correct; video descriptors belong
    in info.features/modality and video files. SONIC's native episode statistics
    likewise exclude video keys; existing non-video statistics remain exact.
    """
    raw, rendered, output = map(lambda p: Path(p).resolve(), (raw_dataset, rendered_dir, output_dir))
    if output.exists() or output == raw or raw in output.parents or output in raw.parents:
        raise DeferredDatasetError('RGB destination must be a new independent directory')
    validation = validate_raw_dataset(raw, require_sealed=True)
    render = json.loads((rendered/'render_report.json').read_text())
    if (render.get('status') != 'complete' or render.get('raw_info_sha256') != validation['raw_info_sha256']
            or float(render.get('fps', 0)) != float(validation['fps'])):
        raise DeferredDatasetError('Render report is not complete or belongs to different raw data')
    indexed = {int(ep['episode_index']): ep for ep in render['episodes']}
    if set(indexed) != {e['episode_index'] for e in validation['episodes']}:
        raise DeferredDatasetError('Rendered episode coverage mismatch')
    partial = output.with_name(output.name+'.assembling-'+uuid.uuid4().hex[:8])
    try:
        shutil.copytree(raw, partial)
        info = json.loads((partial/'meta/info.json').read_text())
        meta = validation['metadata']
        features = copy.deepcopy(meta['expected_video_features'])
        videos = []
        for episode in validation['episodes']:
            index, count = episode['episode_index'], episode['frame_count']
            rendered_episode = indexed[index]
            if (rendered_episode.get('sidecar_sha256') != episode['sidecar_sha256'] or
                    int(rendered_episode.get('frame_count', -1)) != count):
                raise DeferredDatasetError('Rendered state-sidecar alignment mismatch')
            if set(rendered_episode['videos']) != {k.rsplit('.', 1)[-1] for k in features}:
                raise DeferredDatasetError('Rendered camera coverage mismatch')
            for key, feature in features.items():
                camera = key.rsplit('.', 1)[-1]
                entry = rendered_episode['videos'][camera]
                path = entry if isinstance(entry, str) else entry['path']
                source = (rendered/path).resolve()
                if not source.is_relative_to(rendered):
                    raise DeferredDatasetError('Rendered video path escapes staging directory')
                height, width = feature['shape'][:2]
                verified = copy_verified_mp4(source, partial/_video_path(info, index, key),
                    frame_count=count, fps=validation['fps'], width=width, height=height)
                if isinstance(entry, dict) and entry.get('sha256') != verified['sha256']:
                    raise DeferredDatasetError('Rendered video SHA256 mismatch')
                feature['info'] = {'video.height': height, 'video.width': width,
                    'video.codec': verified['codec'], 'video.pix_fmt': 'yuv420p', 'video.is_depth_map': False,
                    'video.fps': validation['fps'], 'video.channels': 3, 'has_audio': False}
                videos.append({'episode_index': index, 'camera': camera, **verified})
        info['features'].update(features)
        info['total_videos'] = len(videos)
        script = info.setdefault('script_config', {})
        script['configuration_scope'] = 'capture-time; current RGB availability is in offline_render'
        if isinstance(script.get('dex3_tactile'), dict):
            script['dex3_tactile']['scope'] = 'capture-time'
        script['offline_render'] = {'status': 'complete', 'rgb_available': True,
            'camera_names': list(meta['expected_camera_names']), 'capture_rgb_available': False,
            'render_report_path': 'meta/scene_recording/render_report.json'}
        atomic_json(partial/'meta/info.json', info)
        modality = json.loads((partial/'meta/modality.json').read_text())
        modality['video'] = copy.deepcopy(meta['expected_video_modality'])
        atomic_json(partial/'meta/modality.json', modality)
        tactile_path = partial/'meta/tactile.json'
        if tactile_path.exists():
            tactile = json.loads(tactile_path.read_text())
            tactile['capture_configuration'] = {'scope': 'capture-time',
                'camera_mode': 'deferred', 'rgb_available': False, 'no_images': True}
            tactile.update(rgb_available=True, no_images=False, capture_rgb_available=False,
                capture_camera_mode='deferred', camera_views=list(meta['expected_camera_names']),
                camera_timestamp_semantics=meta['camera_timestamp_semantics'])
            atomic_json(tactile_path, tactile)
        provenance = partial/'meta/scene_recording'
        shutil.copyfile(rendered/'render_report.json', provenance/'render_report.json')
        link = json.loads((raw/'meta/scene_recording/source_link.json').read_text())
        seal = Path(link['manifest_path']).with_name('deferred_render_complete.json')
        if seal.exists():
            if json.loads(seal.read_text()).get('manifest_sha256') != meta['manifest_sha256']:
                raise DeferredDatasetError('Producer seal manifest SHA256 mismatch')
            shutil.copyfile(seal, provenance/'producer_seal.json')
        elif validation['manifest'].get('producer'):
            raise DeferredDatasetError('Producer completion seal is missing')
        completed = copy.deepcopy(meta)
        completed.update(status='complete', rgb_available=True, assembled_unix_s=time.time(),
            source_raw_dataset=str(raw), source_raw_info_sha256=validation['raw_info_sha256'],
            render_report_sha256=sha256(rendered/'render_report.json'),
            render_report_path='meta/scene_recording/render_report.json',
            producer_seal_path='meta/scene_recording/producer_seal.json' if seal.exists() else None)
        atomic_json(partial/'meta/deferred_render.json', completed)
        result = {'status': 'complete', 'raw_dataset': str(raw), 'output_dataset': str(output),
                  'total_frames': validation['total_frames'], 'videos': videos,
                  'parquet_bytes_preserved': True, 'mp4_reencoded': False}
        atomic_json(partial/'meta/deferred_render_completion.json', result)
        partial.replace(output)
        return result
    except Exception as exc:
        if partial.exists():
            atomic_json(partial/'meta/deferred_render.json', {'status': 'failed', 'rgb_available': False,
                'error': f'{type(exc).__name__}: {exc}', 'source_raw_dataset': str(raw)})
            if (partial/'meta/deferred_render_completion.json').exists():
                atomic_json(partial/'meta/deferred_render_completion.json', {'status': 'failed', 'rgb_available': False})
        raise
