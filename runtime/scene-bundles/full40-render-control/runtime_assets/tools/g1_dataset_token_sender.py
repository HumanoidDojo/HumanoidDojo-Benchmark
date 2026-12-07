"""Read recorded 30 or 50 Hz SONIC tokens and publish selected frames unchanged.

Loading is read-only and does not import the policy stream, OpenCV or ZMQ.
Pass ``expected_fps=30`` for a 30 Hz source; the default still requires 50 Hz.
``start()`` optionally owns a local PUB socket in one 50 Hz worker thread.
It repeats frame zero and start commands during bootstrap. The first explicit
``publish_frame(i)`` ends bootstrap and waits until that exact data frame has
been published. Wall time never advances the selected dataset frame.

Callers that already own a synchronous publisher can use ``packet(i, seq)``
and ``command_packet(...)`` without starting the optional worker.
Source frames are never interpolated or automatically advanced. For causal
30-to-50 Hz replay, callers may select source frame ``k * 30 // 50`` on native
policy step ``k`` while that source index remains inside the episode.
"""
from __future__ import annotations

from collections import deque
import hashlib
import importlib.util
import json
import operator
from pathlib import Path
import threading
import time
import traceback

import numpy as np


FPS = 50.0
SUPPORTED_SOURCE_FPS = (30.0, 50.0)
FEATURE_WIDTHS = {
    'action.motion_token': 64,
    'teleop.left_hand_joints': 7,
    'teleop.right_hand_joints': 7,
}


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _index(value, label):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{label} must be an integer, not bool')
    try:
        return operator.index(value)
    except TypeError as error:
        raise ValueError(f'{label} must be an integer') from error


def _wire_builder(sonic_root):
    # Load the requested installation's exact lightweight builder. Importing
    # its package graph can select a different installed gear_sonic checkout.
    path = Path(sonic_root).resolve() / 'gear_sonic/utils/teleop/zmq/zmq_planner_sender.py'
    if not path.is_file():
        raise FileNotFoundError(f'Missing SONIC ZMQ message builder: {path}')
    spec = importlib.util.spec_from_file_location('_g1_dataset_token_wire', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(module.pack_pose_message) or not callable(module.build_command_message):
        raise ValueError(f'Unsupported SONIC ZMQ message builder: {path}')
    return module, path


def _load_episode(dataset, episode, expected_fps):
    import pyarrow as pa
    import pyarrow.parquet as pq

    dataset = Path(dataset).expanduser().resolve()
    info_path = dataset / 'meta/info.json'
    info = json.loads(info_path.read_text(encoding='utf-8'))
    fps = info.get('fps')
    if (isinstance(fps, bool) or not isinstance(fps, (int, float))
            or not np.isfinite(fps) or fps != expected_fps):
        raise ValueError(f'Expected dataset fps={expected_fps:g}, got {fps!r}')
    for name, width in FEATURE_WIDTHS.items():
        feature = info.get('features', {}).get(name)
        if not isinstance(feature, dict) or feature.get('shape') != [width]:
            raise ValueError(f'Expected metadata feature {name} shape [{width}]')
        if feature.get('dtype') not in ('float32', 'float64'):
            raise ValueError(f'Expected floating-point metadata feature {name}')
    chunks_size = _index(info.get('chunks_size', 1000), 'chunks_size')
    if chunks_size <= 0:
        raise ValueError('chunks_size must be positive')
    template = info.get('data_path')
    if not isinstance(template, str):
        raise ValueError('Missing dataset data_path template')
    try:
        relative = Path(template.format(episode_chunk=episode // chunks_size, episode_index=episode))
    except (KeyError, ValueError, IndexError) as error:
        raise ValueError(f'Unsupported data_path template: {template!r}') from error
    path = (dataset / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(dataset) or path.suffix != '.parquet':
        raise ValueError('data_path must resolve to a parquet file inside the dataset')
    columns = [*FEATURE_WIDTHS, 'timestamp', 'frame_index', 'episode_index']
    table = pq.read_table(path, columns=columns)
    count = table.num_rows
    if count == 0:
        raise ValueError('Episode is empty')
    arrays = []
    for name, width in FEATURE_WIDTHS.items():
        column = table.column(name)
        kind = column.type
        if (not (pa.types.is_list(kind) or pa.types.is_fixed_size_list(kind)
                 or pa.types.is_large_list(kind)) or not pa.types.is_floating(kind.value_type)
                or column.null_count):
            raise ValueError(f'{name} must contain non-null lists of floating-point values')
        try:
            value = np.asarray(column.to_pylist(), dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise ValueError(f'Invalid row shape or values in {name}') from error
        if value.shape != (count, width) or not np.isfinite(value).all():
            raise ValueError(f'{name} must have finite shape ({count}, {width}), got {value.shape}')
        with np.errstate(over='ignore', invalid='ignore'):
            value = np.ascontiguousarray(value, dtype=np.float32)
        if not np.isfinite(value).all():
            raise ValueError(f'{name} contains values not representable as finite float32')
        value.setflags(write=False)
        arrays.append(value)
    for name in ('frame_index', 'episode_index'):
        column = table.column(name)
        if not pa.types.is_integer(column.type) or column.null_count:
            raise ValueError(f'{name} must be a non-null integer column')
        value = column.to_numpy(zero_copy_only=False)
        expected = np.arange(count, dtype=np.int64) if name == 'frame_index' else episode
        if not np.all(value == expected):
            raise ValueError(f'{name} must be contiguous zero-based frames of episode {episode}')
    column = table.column('timestamp')
    if not pa.types.is_floating(column.type) or column.null_count:
        raise ValueError('timestamp must be a non-null floating-point column')
    raw_time = column.to_numpy(zero_copy_only=False)
    timestamps = np.asarray(raw_time, dtype=np.float64)
    expected = np.arange(count, dtype=np.float64) / expected_fps
    # Relative float32 timestamps lose microseconds in long episodes. Admit
    # only their storage precision, rather than accepting millisecond jitter.
    tolerance = 2 * np.abs(np.spacing(expected.astype(raw_time.dtype))).astype(np.float64) + 1e-8
    if (not np.isfinite(timestamps).all() or (count > 1 and not np.all(np.diff(timestamps) > 0))
            or not np.all(np.abs(timestamps - expected) <= tolerance)):
        raise ValueError(f'timestamp must start at zero and follow the contiguous {expected_fps:g} Hz frame grid')
    timestamps.setflags(write=False)
    return dataset, info_path, path, arrays, timestamps


class DatasetTokenSender:
    """Read-only 30/50 Hz episode and optional acknowledged 50 Hz publisher.

    ``expected_fps`` defaults to 50 for compatibility and must match metadata
    and timestamps. ``fps`` and ``source_fps`` describe that source rate;
    ``publish_fps`` is the optional worker's native 50 Hz rate. ``duration_s``
    is ``frame_count / source_fps``; ``last_timestamp_s`` is the last sample's
    grid timestamp. ``sha256`` hashes the original parquet bytes.
    ``set_frame`` waits for publication by default; this acknowledges the PUB
    send, not delivery or execution by a SONIC subscriber.
    """

    def __init__(self, dataset, episode, sonic_root, port, *, expected_fps=FPS):
        episode = _index(episode, 'episode')
        port = _index(port, 'port')
        if episode < 0 or not 1 <= port <= 65535:
            raise ValueError('episode must be nonnegative and port must be in 1..65535')
        if (isinstance(expected_fps, (bool, np.bool_))
                or not isinstance(expected_fps, (int, float, np.integer, np.floating))
                or not np.isfinite(expected_fps) or expected_fps not in SUPPORTED_SOURCE_FPS):
            raise ValueError(f'expected_fps must be 30 or 50, got {expected_fps!r}')
        self.fps = self.source_fps = float(expected_fps)
        self.publish_fps = FPS
        self.episode, self.port = episode, port
        self.sonic_root = Path(sonic_root).expanduser().resolve()
        self.dataset, self.info_path, self.parquet_path, arrays, self.timestamps = _load_episode(
            dataset, episode, self.source_fps)
        self.tokens, self.left, self.right = arrays
        self.frame_count = len(self.tokens)
        self.duration_s = self.frame_count / self.source_fps
        self.last_timestamp_s = float(self.timestamps[-1])
        self.sha256 = self.parquet_sha256 = _sha256(self.parquet_path)
        self.info_sha256 = _sha256(self.info_path)
        self._wire, self.wire_builder_path = _wire_builder(self.sonic_root)
        self.wire_builder_sha256 = _sha256(self.wire_builder_path)
        self.endpoint = f'tcp://127.0.0.1:{self.port}'
        self._condition = threading.Condition()
        self._selection_lock = threading.Lock()
        self._stopped, self._ready = threading.Event(), threading.Event()
        self._thread = None
        self._state = 'loaded'
        self._selected = 0
        self._bootstrap = True
        self._generation = self._published_generation = 0
        self._published = self._commands = self._selected_requests = 0
        self._transport_index = 0
        self._last_data_frame = self._last_transport_index = None
        self._last_publish_time = None
        self._max_publish_gap_s = 0.
        self._schedule_resets = 0
        self._frame_publish_counts = np.zeros(self.frame_count, dtype=np.int64)
        self._exceptions = deque(maxlen=8)

    def _frame(self, index):
        index = _index(index, 'data frame')
        if not 0 <= index < self.frame_count:
            raise IndexError(f'Data frame {index} outside 0..{self.frame_count - 1}')
        return index

    def packet(self, index, transport_frame_index):
        """Build a version-4 pose packet without sockets or state changes."""
        index = self._frame(index)
        sequence = _index(transport_frame_index, 'transport frame_index')
        if sequence < 0 or sequence > np.iinfo(np.int64).max:
            raise ValueError('transport frame_index must be a nonnegative int64')
        return self._wire.pack_pose_message({
            'token_state': self.tokens[index][None],
            'frame_index': np.array([sequence], dtype=np.int64),
            'left_hand_joints': self.left[index][None],
            'right_hand_joints': self.right[index][None],
        }, version=4)

    def command_packet(self, *, start=False, stop=False):
        return self._wire.build_command_message(start=bool(start), stop=bool(stop), planner=False)

    def start(self):
        """Bind the optional worker and begin repeating the first data frame."""
        with self._condition:
            if self._state == 'running':
                return self
            if self._state != 'loaded':
                raise RuntimeError(f'Cannot start token sender in state {self._state}')
            self._state = 'starting'
            self._thread = threading.Thread(target=self._run, name='dataset-token-sender', daemon=True)
            self._thread.start()
        if not self._ready.wait(5.):
            self.close()
            raise TimeoutError('Token sender did not bind within five seconds')
        with self._condition:
            if self._state != 'running':
                raise RuntimeError(f'Token sender startup failed: {list(self._exceptions)}')
        return self

    def set_frame(self, index, *, wait=True, timeout=2.):
        """Select exactly this data frame; by default wait for its PUB send.

        Requests are serialized until acknowledged, including concurrent
        callers. Repeated selections are allowed. Non-waiting calls explicitly
        permit superseding a selection before its next scheduled publication.
        """
        index = self._frame(index)
        if not np.isfinite(timeout) or timeout <= 0:
            raise ValueError('timeout must be finite and positive')
        with self._selection_lock:
            with self._condition:
                if self._state != 'running':
                    raise RuntimeError(f'Token sender is not running: {self._state}; {list(self._exceptions)}')
                self._selected, self._bootstrap = index, False
                self._generation += 1
                self._selected_requests += 1
                generation = self._generation
                if not wait:
                    return {'data_frame': index, 'generation': generation, 'acknowledged': False}
                deadline = time.monotonic() + timeout
                while self._published_generation < generation:
                    if self._state != 'running' or self._stopped.is_set():
                        raise RuntimeError(f'Token sender stopped before ACK: {self._state}; {list(self._exceptions)}')
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(f'Data frame {index} was not published within {timeout} seconds')
                    self._condition.wait(remaining)
                return {'data_frame': index, 'generation': generation, 'acknowledged': True,
                        'transport_frame_index': self._last_transport_index}

    def publish_frame(self, index, *, timeout=2.):
        """Synchronous ACK alias used before advancing the corresponding sim frame."""
        return self.set_frame(index, wait=True, timeout=timeout)

    def snapshot(self):
        with self._condition:
            return {'state': self._state, 'running': self._state == 'running',
                    'dataset': str(self.dataset), 'episode': self.episode, 'parquet': str(self.parquet_path),
                    'sha256': self.sha256, 'info_sha256': self.info_sha256,
                    'wire_builder': str(self.wire_builder_path), 'wire_builder_sha256': self.wire_builder_sha256,
                    'frame_count': self.frame_count, 'fps': self.fps, 'source_fps': self.source_fps,
                    'publish_fps': self.publish_fps, 'duration_s': self.duration_s,
                    'last_timestamp_s': self.last_timestamp_s, 'endpoint': self.endpoint,
                    'bootstrap': self._bootstrap, 'selected_data_frame': self._selected,
                    'published': self._published, 'start_stop_commands_published': self._commands,
                    'selection_requests': self._selected_requests,
                    'selected_generation': self._generation, 'published_generation': self._published_generation,
                    'last_published_data_frame': self._last_data_frame,
                    'last_transport_frame_index': self._last_transport_index,
                    'unique_data_frames_published': int(np.count_nonzero(self._frame_publish_counts)),
                    'max_publish_gap_s': self._max_publish_gap_s, 'schedule_resets': self._schedule_resets,
                    'exceptions': list(self._exceptions),
                    'ack_semantics': 'PUB send completed; subscriber reception/execution is not acknowledged'}

    def _failure(self, error):
        with self._condition:
            self._exceptions.append({'type': type(error).__name__, 'message': str(error),
                                     'traceback': traceback.format_exc(limit=5)})
            self._state = 'failed'
            self._condition.notify_all()

    def _run(self):
        context = socket = None
        try:
            import zmq
            context = zmq.Context()
            socket = context.socket(zmq.PUB)
            socket.setsockopt(zmq.LINGER, 0)
            socket.setsockopt(zmq.SNDHWM, 4)
            socket.bind(self.endpoint)
            with self._condition:
                self._state = 'running'
                self._condition.notify_all()
            self._ready.set()
            created = deadline = time.monotonic()
            last_start = -float('inf')
            while not self._stopped.wait(max(0., deadline - time.monotonic())):
                with self._condition:
                    index, generation, bootstrap = self._selected, self._generation, self._bootstrap
                    sequence = self._transport_index
                socket.send(self.packet(index, sequence), flags=zmq.DONTWAIT)
                now = time.monotonic()
                with self._condition:
                    if self._last_publish_time is not None:
                        self._max_publish_gap_s = max(self._max_publish_gap_s, now - self._last_publish_time)
                    self._last_publish_time = now
                    self._published += 1
                    self._transport_index += 1
                    self._last_data_frame, self._last_transport_index = index, sequence
                    self._frame_publish_counts[index] += 1
                    self._published_generation = generation
                    self._condition.notify_all()
                if bootstrap and now - created >= .2 and now - last_start >= .5:
                    socket.send(self.command_packet(start=True), flags=zmq.DONTWAIT)
                    last_start = now
                    with self._condition:
                        self._commands += 1
                deadline += 1. / self.publish_fps
                if deadline < now:
                    with self._condition:
                        self._schedule_resets += 1
                    deadline = now + 1. / self.publish_fps
        except Exception as error:
            self._failure(error)
        finally:
            self._ready.set()
            if socket is not None:
                try:
                    socket.send(self.command_packet(stop=True), flags=zmq.DONTWAIT)
                    with self._condition:
                        self._commands += 1
                except Exception as error:
                    self._failure(error)
                socket.close(linger=0)
            if context is not None:
                context.term()
            with self._condition:
                if self._state != 'failed':
                    self._state = 'closed'
                self._condition.notify_all()

    def close(self):
        """Stop and join the worker; sockets are closed in their owner thread."""
        self._stopped.set()
        with self._condition:
            if self._state == 'loaded':
                self._state = 'closed'
            self._condition.notify_all()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.)
            if thread.is_alive():
                raise TimeoutError('Token sender did not close within two seconds')

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.close()
