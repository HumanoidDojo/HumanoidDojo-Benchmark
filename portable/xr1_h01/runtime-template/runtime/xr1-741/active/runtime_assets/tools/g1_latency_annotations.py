"""Map observed stream timeouts to the frames actually written to each video."""
import json
import math
from pathlib import Path
import time

from g1_tactile import PREFIX, tactile_frame


def latency_sample(collector, tactile=None, sonic_latency_ms=None):
    """Read diagnostics without deciding whether a frame may be recorded."""
    wall, mono = time.time(), time.monotonic()
    issues = []

    def check(stream, age, limit, missing=False):
        reason = ('missing' if missing else 'invalid_timestamp' if not math.isfinite(age) or age < 0
                  else 'stale' if age > limit else None)
        if reason is not None:
            issues.append(dict(stream=stream, reason=reason, threshold_ms=limit * 1000,
                               age_ms=age * 1000 if not missing and math.isfinite(age) else None))

    check('robot_state', mono - collector.state_receive_monotonic, .1,
          collector.latest_proprio_msg is None)
    if collector.teleop_required:
        check('manager', mono - collector.manager_receive_monotonic, .5,
              collector.manager_receive_monotonic <= 0)
        mode = collector.current_stream_mode
        if mode in (1, 4, 2, 3, 5):
            pose = mode in (1, 4)
            msg = collector.latest_sonic_msg if pose else collector.latest_planner_msg
            received = collector.pose_receive_monotonic if pose else collector.planner_receive_monotonic
            age = mono - received
            if msg is not None:
                wall_age = wall - msg.get('receive_timestamp', wall)
                age = max(age, wall_age) if math.isfinite(wall_age) and wall_age >= 0 else wall_age
                if sonic_latency_ms is not None and math.isfinite(age) and age >= 0:
                    age = max(age, sonic_latency_ms / 1000)
            check('pose' if pose else 'planner', age, .1 if pose else .2, msg is None)

    cameras = collector.latest_image_msg or {}
    for name in collector.camera_names:
        stamp = cameras.get('timestamps', {}).get(name)
        check('camera.' + name, wall - stamp if stamp is not None else 0,
              collector.image_max_age, stamp is None or name not in cameras.get('images', {}))
    client = collector.capture_camera_client
    if client is not None and client.active:
        check('camera_stream', mono - client.last_new, client.gap_limit)

    if tactile is None:
        tactile = tactile_frame(collector.packets, collector.state_receive_time,
                                collector.tactile_source, collector.sensor_capacity, collector.tactile_max_age)
    for index, side in enumerate(('left', 'right')):
        stamp = float(tactile[PREFIX + 'source_unix_s'][index])
        age = max(wall - stamp, float(tactile[PREFIX + 'age_s'][index]))
        check('tactile.' + side, age, collector.tactile_max_age, stamp <= 0)
    return wall, mono, issues


class LatencyAnnotations:
    """Accumulate intervals in memory; atomically write JSON after episode save.

    Hook the local exporter instance's save method so manual discard, reset and
    cleanup use exactly the same episode index and final video file paths.
    No disk work is performed by observe(), the per-frame recording path.
    """
    def __init__(self, exporter, thresholds):
        self.exporter = exporter
        self.fps = float(exporter.fps)
        self.thresholds = thresholds
        self.episode = None
        self.events = []
        self.active = {}
        self.original_save = exporter.save_episode
        exporter.save_episode = self.save_episode

    def begin(self, episode):
        self.episode = int(episode)
        self.events, self.active = [], {}
        self.started_unix_s = time.time()

    def _end(self, key, wall, mono, reason):
        event = self.active.pop(key)
        event['end_unix_s'] = wall
        event['observed_duration_s'] = max(0., mono - event.pop('_start_mono'))
        event['end_reason'] = reason

    def observe(self, episode, frame_index, appended, sample, epoch=None, mode=None):
        wall, mono, issues = sample
        if self.episode != int(episode):
            self.begin(episode)
        current = {(item['stream'], item['reason']): item for item in issues}
        for key in list(self.active):
            if key not in current:
                self._end(key, wall, mono, 'cleared_at_next_check')
        for key, item in current.items():
            event = self.active.get(key)
            if event is None:
                event = dict(event_id=len(self.events), stream=item['stream'], reason=item['reason'],
                    threshold_ms=item['threshold_ms'], max_age_ms=None,
                    start_unix_s=wall, last_observed_unix_s=wall, _start_mono=mono,
                    simulation_epoch=epoch, stream_mode=mode,
                    start_frame_index=int(frame_index), end_frame_index_exclusive=int(frame_index),
                    video_start_s=frame_index / self.fps, video_end_s=frame_index / self.fps,
                    recorded_frame_count=0, skipped_sample_count=0, skipped_boundaries=[])
                self.events.append(event)
                self.active[key] = event
            age = item['age_ms']
            if age is not None:
                event['max_age_ms'] = age if event['max_age_ms'] is None else max(event['max_age_ms'], age)
            event['last_observed_unix_s'] = wall
            if appended:
                event['recorded_frame_count'] += 1
                event['end_frame_index_exclusive'] = int(frame_index) + 1
                event['video_end_s'] = (frame_index + 1) / self.fps
            else:
                event['skipped_sample_count'] += 1
                boundaries = event['skipped_boundaries']
                if not boundaries or boundaries[-1]['before_frame_index'] != frame_index:
                    boundaries.append(dict(after_frame_index=int(frame_index) - 1 if frame_index else None,
                        before_frame_index=int(frame_index), video_time_s=frame_index / self.fps,
                        first_observed_unix_s=wall, last_observed_unix_s=wall, skipped_sample_count=0))
                boundaries[-1]['skipped_sample_count'] += 1
                boundaries[-1]['last_observed_unix_s'] = wall

    def save_episode(self, *args, **kwargs):
        episode = int(self.exporter.episode_buffer['episode_index'])
        count = int(self.exporter.episode_buffer.get('size', 0))
        if self.episode != episode:
            self.begin(episode)
        wall, mono = time.time(), time.monotonic()
        for key in list(self.active):
            self._end(key, wall, mono, 'episode_end')
        # Capture the end time before native video encoding / Parquet saving.
        result = self.original_save(*args, **kwargs)
        videos = {key.rsplit('.', 1)[-1]: str(self.exporter.meta.get_video_file_path(episode, key))
                  for key in self.exporter.meta.video_keys}
        for event in self.events:
            for boundary in event['skipped_boundaries']:
                boundary['before_frame_exists'] = boundary['before_frame_index'] < count
        report = dict(schema_version=1, episode_index=episode, fps=self.fps,
            frame_count=count, video_duration_s=count / self.fps,
            discarded=episode in self.exporter.meta.info.get('discarded_episode_indices', []),
            video_files=videos, data_file=str(self.exporter.meta.get_data_file_path(episode)),
            recording_start_unix_s=self.started_unix_s, recording_end_unix_s=wall,
            thresholds_ms=self.thresholds,
            frame_index_base=0, frame_range_end='exclusive',
            time_mapping='video_time_s = frame_index / fps; the same index applies to every video view',
            observation_scope='collector checks during recording; consecutive checks of each issue form one event',
            skipped_time_mapping='Skipped samples have no video frame; boundaries identify the insertion point. '
                                 'before_frame_exists=false means the episode ended before another frame was written.',
            end_reason_semantics='cleared_at_next_check includes recovery or a stream no longer being required; '
                                 'episode_end does not imply recovery',
            event_count=len(self.events), events=self.events)
        destination = Path(self.exporter.root) / 'latency_annotations' / f'episode_{episode:06d}.json'
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
        temporary.replace(destination)
        print(f'Latency annotations: {destination} ({len(self.events)} events)', flush=True)
        self.episode = None
        self.events, self.active = [], {}
        return result
