"""Extend the installed SONIC LeRobot collector with source-labelled Dex3 tactile data."""
import argparse
from collections import deque
import copy
from datetime import datetime
import fcntl
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import signal
import socket
import sys
import tempfile
import time

import numpy as np

from g1_tactile import tactile_features, tactile_frame, tactile_metadata
from g1_capture_quality import TimingThresholdMonitor
from g1_camera_client import CaptureCameraClient
from g1_latency_annotations import LatencyAnnotations, latency_sample
from g1_benchmark_results import BenchmarkEpisodeLinks, atomic_json

ROOT = Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl')
ROLLOVER_IDENTITY_ENV = 'G1_COLLECTOR_ROLLOVER_IDENTITY'


def collector_stream_identity(source, sonic_host, sonic_port, state_host, state_port):
    """Identify the input, independently of output names and script symlinks."""
    def host_identity(host):
        host = host.strip().strip('[]').lower().rstrip('.')
        if host == 'localhost':
            return '127.0.0.1'
        try:
            return str(ipaddress.ip_address(host))
        except ValueError:
            # Normalize DNS aliases that connect to the same IPv4 producer.
            try:
                addresses = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
                ordered = sorted((family != socket.AF_INET, address[0])
                                 for family, _, _, _, address in addresses)
                return ordered[0][1]
            except (OSError, IndexError):
                return host
    return dict(source=source, sonic_host=host_identity(sonic_host), sonic_port=int(sonic_port),
                state_host=host_identity(state_host), state_port=int(state_port))


def existing_collector(identity, *, proc_directory=Path('/proc'), script_path=None):
    """Find collectors started before the singleton guard was installed."""
    script_path = Path(script_path or __file__).resolve()
    options = {'--source': 'sim', '--sonic-zmq-host': '127.0.0.1', '--sonic-zmq-port': None,
               '--state-zmq-host': '127.0.0.1', '--state-zmq-port': None}
    for process in proc_directory.iterdir():
        if not process.name.isdigit() or int(process.name) == os.getpid():
            continue
        try:
            if process.stat().st_uid != os.getuid():
                continue
            state = (process / 'stat').read_text().rsplit(')', 1)[1].split()[0]
            if state in ('Z', 'X'):
                continue
            executable = (process / 'exe').resolve().name
            if re.fullmatch(r'python(?:\d+(?:\.\d+)*)?', executable) is None:
                continue
            argv = (process / 'cmdline').read_bytes().decode().rstrip('\0').split('\0')
            arguments = None
            index = 1
            while index < len(argv):
                argument = argv[index]
                if argument in ('-c', '-m') or re.match(r'^-[bBdEiIOqRsSuvVx]*(c|m)', argument):
                    break
                if argument in ('-W', '-X', '--check-hash-based-pycs'):
                    index += 2
                    continue
                if argument.startswith('-') and argument != '--':
                    index += 1
                    continue
                if argument == '--':
                    index += 1
                    argument = argv[index]
                candidate = Path(argument)
                if not candidate.is_absolute():
                    candidate = (process / 'cwd').resolve() / candidate
                if candidate.resolve() == script_path:
                    arguments = argv[index + 1:]
                break
            if arguments is None:
                continue
            selected = dict(options)
            for index, argument in enumerate(arguments):
                key, separator, value = argument.partition('=')
                if key in selected:
                    selected[key] = value if separator else arguments[index + 1]
            source = selected['--source']
            base = 15555 if source == 'sim' else 5555
            peer_identity = collector_stream_identity(
                source, selected['--sonic-zmq-host'], selected['--sonic-zmq-port'] or base + 1,
                selected['--state-zmq-host'], selected['--state-zmq-port'] or base + 2)
            if peer_identity == identity:
                return int(process.name)
        except (OSError, ValueError, IndexError, UnicodeError):
            # A peer may exit between any two /proc reads.
            continue
    return None


class CollectorStreamLock:
    """One collector per input stream, including while waiting for calibration."""
    def __init__(self, identity, *, dataset_name, lock_directory=None):
        self.fd = None
        directory = (Path(lock_directory) if lock_directory is not None else
                     Path(tempfile.gettempdir()) / f'g1-sonic-collector-{os.getuid()}')
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if directory.is_symlink() or directory.stat().st_uid != os.getuid():
            raise RuntimeError(f'采集器锁目录不安全：{directory}')
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        self.path = directory / (key + '.lock')
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                try:
                    owner = json.loads(os.read(fd, 8192)).get('pid', '未知')
                except (ValueError, OSError):
                    owner = '未知'
                raise RuntimeError(f'同一数据流已有采集器运行（PID {owner}）；'
                                   '请使用当前采集器保存数据，勿重复启动。') from None
            record = dict(pid=os.getpid(), dataset_name=dataset_name, stream=identity,
                          started_unix_s=time.time())
            os.ftruncate(fd, 0)
            os.write(fd, json.dumps(record, ensure_ascii=False).encode())
            self.fd = fd
        except BaseException:
            os.close(fd)
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


class DatasetRollover(RuntimeError):
    """A verified producer change needs a new immutable raw dataset."""
    def __init__(self, record):
        super().__init__('Simulator manifest changed; starting a new recording dataset')
        self.record = record


def verified_capture_manifest(packet, expected_identity=None, expected_cameras=None):
    """Validate a prospective binding without changing any collector state."""
    from g1_scene_recording import load_manifest, decode_scene_snapshot
    snapshot = packet.get('scene_snapshot')
    if not isinstance(snapshot, dict) or snapshot.get('epoch') != packet.get('simulation_epoch'):
        raise ValueError('Scene snapshot does not match the announced simulation epoch')
    digest = snapshot.get('manifest_sha256')
    if not isinstance(digest, str) or re.fullmatch(r'[0-9a-f]{64}', digest) is None:
        raise ValueError('Invalid producer scene manifest SHA256')
    path = Path(snapshot['manifest_path'])
    with path.open('rb') as stream:
        raw = stream.read(8 * 1024 * 1024 + 1)
    if len(raw) > 8 * 1024 * 1024 or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('Producer scene manifest SHA256 mismatch')
    manifest = load_manifest(path, expected_sha256=digest, verify_files=True)
    decode_scene_snapshot(snapshot)
    identity = {key: manifest.get(key) for key in ('scene', 'task')}
    if any(not isinstance(value, str) or not value for value in identity.values()):
        raise ValueError('Producer scene manifest lacks scene/task identity')
    if expected_identity is not None and identity != expected_identity:
        raise ValueError(f'Scene/task changed from {expected_identity} to {identity}; '
                         'start a collector with the correct task prompt')
    for key in ('scene', 'task'):
        announced = packet.get('collection_' + key)
        if announced is not None and announced != identity[key]:
            raise ValueError('Producer packet/manifest scene/task mismatch')
    if expected_cameras is not None and set(manifest['camera_names']) != set(expected_cameras):
        raise ValueError('Producer cameras do not match the recording schema')
    return manifest


def rollover_command(argv):
    """Keep collector options, but allocate a fresh numbered destination."""
    result = [sys.executable, str(Path(__file__).resolve())]
    options = iter(argv[1:])
    for option in options:
        if option == '--existing-dataset':
            next(options)
        elif not option.startswith('--existing-dataset='):
            result.append(option)
    return result + ['--existing-dataset', 'new']


def track_collection_status(exporter):
    """Publish decisions after the native writer has committed an episode."""
    from g1_collection_status import CollectionStatus
    status = CollectionStatus(exporter.root)
    original_save = exporter.save_episode

    def save_with_status(*args, **kwargs):
        index = int(exporter.episode_buffer['episode_index'])
        result = original_save(*args, **kwargs)
        status.saved(index, index in exporter.meta.info.get('discarded_episode_indices', []))
        return result

    exporter.save_episode = save_with_status
    return status


class SpatialRandomizationEpisodeLinks:
    """Bind cases to actual appended frames, then save metadata with the episode.

    Cases are indexed by simulation epoch rather than the latest packet: reset
    notifications can arrive before the previous recording has been saved.
    The real-time path keeps only small summaries in memory. Full manifests and
    initial-state arrays remain at the paths published by the simulator.
    """
    FIELDS = ('case_id', 'episode_seed', 'profile', 'manifest_path',
              'initial_state_path', 'config_sha256')

    def __init__(self, exporter, epoch_provider):
        self.exporter = exporter
        self.epoch_provider = epoch_provider
        self.cases = {}
        self.bindings = {}
        original_add = exporter.add_frame
        original_save = exporter.save_episode

        def add_frame(*args, **kwargs):
            epoch = self.epoch_provider()
            index = int(exporter.episode_buffer['episode_index'])
            count = int(exporter.episode_buffer.get('size', 0))
            binding = self.bindings.get(index)
            if binding is not None and binding['simulation_epoch'] != epoch:
                raise ValueError('A recording episode cannot span simulation epochs')
            result = original_add(*args, **kwargs)
            if epoch is not None and int(exporter.episode_buffer.get('size', 0)) > count:
                if binding is None:
                    binding = self.bindings[index] = dict(
                        episode_index=index, simulation_epoch=epoch,
                        spatial_randomization=None)
                case = self.cases.get(epoch)
                if case is not None and binding['spatial_randomization'] is None:
                    binding['spatial_randomization'] = dict(case)
            return result

        def save_episode(*args, **kwargs):
            index = int(exporter.episode_buffer['episode_index'])
            count = int(exporter.episode_buffer.get('size', 0))
            binding = self.bindings.get(index)
            result = original_save(*args, **kwargs)
            if binding is not None:
                case = binding['spatial_randomization'] or self.cases.get(binding['simulation_epoch'])
                if case is not None:
                    record = dict(binding, schema_version=1, frame_count=count,
                                  spatial_randomization=dict(case),
                                  discarded=index in exporter.meta.info.get('discarded_episode_indices', []))
                    record.update(self._portable_evidence(case))
                    atomic_json(exporter.meta.root/'meta/spatial_randomization'/f'episode_{index:06d}.json',
                                record)
                self.bindings.pop(index, None)
            return result

        exporter.add_frame = add_frame
        exporter.save_episode = save_episode

    def _portable_evidence(self, case):
        """Copy bounded reset evidence at save time; external failures are metadata.

        Preserve the original manifest bytes and source-path summary. Separate
        dataset-relative paths make their copies usable after moving a dataset.
        A case directory is immutable once copied, including across episodes.
        """
        unavailable = dict(evidence_available=False, dataset_manifest_path=None,
                           dataset_manifest_sha256=None, dataset_initial_state_path=None,
                           dataset_initial_state_sha256=None)

        def read_limited(path, limit):
            with Path(path).open('rb') as stream:
                value = stream.read(limit + 1)
            if len(value) > limit:
                raise ValueError(f'Reset evidence exceeds {limit} bytes: {path}')
            return value

        try:
            case_id = case['case_id']
            if not re.fullmatch(r'[A-Za-z0-9_.-]{1,160}', case_id) or case_id in ('.', '..'):
                raise ValueError('Invalid reset evidence case identifier')
            manifest_bytes = read_limited(case['manifest_path'], 4 * 1024 * 1024)
            manifest = json.loads(manifest_bytes)
            if (not isinstance(manifest, dict) or manifest.get('case_id') != case_id
                    or manifest.get('config_sha256') != case['config_sha256']):
                raise ValueError('Reset manifest case_id/config_sha256 does not match episode')
            state_bytes = read_limited(case['initial_state_path'], 64 * 1024 * 1024)
            state_hash = hashlib.sha256(state_bytes).hexdigest()
            if manifest.get('initial_state_sha256', state_hash) != state_hash:
                raise ValueError('Reset initial-state SHA256 does not match manifest')
            relative = Path('meta/spatial_randomization/cases') / case_id
            folder = self.exporter.meta.root / relative
            if not folder.resolve().is_relative_to(self.exporter.meta.root.resolve()):
                raise ValueError('Reset evidence destination escapes dataset')
            contents = {'manifest.json': manifest_bytes, 'initial_state.npz': state_bytes}
            # Check all existing files before writing; never replace evidence
            # already referenced by another saved episode of the same case.
            for name, content in contents.items():
                destination = folder / name
                if destination.is_symlink():
                    raise ValueError(f'Reset evidence destination is a symlink: {destination}')
                if destination.exists() and read_limited(destination, len(content)) != content:
                    raise ValueError(f'Conflicting saved reset evidence: {destination}')
            folder.mkdir(parents=True, exist_ok=True)
            for name, content in contents.items():
                destination = folder / name
                if not destination.exists():
                    temporary = destination.with_name(destination.name + '.tmp')
                    temporary.write_bytes(content)
                    temporary.replace(destination)
            return dict(evidence_available=True, evidence_reason=None,
                        dataset_manifest_path=(relative/'manifest.json').as_posix(),
                        dataset_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
                        dataset_initial_state_path=(relative/'initial_state.npz').as_posix(),
                        dataset_initial_state_sha256=state_hash)
        except (OSError, ValueError, TypeError) as exc:
            return dict(unavailable, evidence_reason=f'{type(exc).__name__}: {exc}')

    def observe(self, packet):
        epoch = packet.get('simulation_epoch')
        case = packet.get('spatial_randomization')
        if epoch is None or case is None:
            return
        if not isinstance(case, dict) or any(field not in case for field in self.FIELDS):
            raise ValueError('Incomplete spatial randomization case summary')
        summary = {field: case[field] for field in self.FIELDS}
        if (any(not isinstance(summary[field], str) or not summary[field]
                for field in self.FIELDS if field != 'episode_seed')
                or not isinstance(summary['episode_seed'], int)
                or isinstance(summary['episode_seed'], bool)
                or len(json.dumps(summary, allow_nan=False)) > 8192):
            raise ValueError('Invalid spatial randomization case summary')
        previous = self.cases.get(epoch)
        if previous is not None and previous != summary:
            raise ValueError('Spatial randomization case changed within one simulation epoch')
        self.cases[epoch] = summary


def create_session_exporter(native, destination, existing='new', **kwargs):
    """Create a fresh session, preserving even incomplete existing datasets.

    The upstream create() can reopen a directory without checking our extended
    schema. Serialize name selection and creation across our local exporters so
    two simultaneous launches cannot accidentally append to the same dataset.
    """
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with open(destination.parent / '.dataset-create.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        selected = destination
        index = 0
        while selected.exists() or selected.is_symlink():
            if existing == 'error':
                raise FileExistsError(f'Dataset exists: {destination}')
            index += 1
            selected = destination.with_name(f'{destination.name}_{index:03d}')
        if selected != destination:
            print(f'Dataset exists; preserved: {destination}\nNew recording session: {selected}', flush=True)
        else:
            print(f'New recording session: {selected}', flush=True)
        return native.Gr00tDataExporter.create(save_root=selected, **kwargs)


def collector_class(native):
    import zmq

    class TactileCollector(native.GrootDataCollector):
        def __init__(self, *args, tactile_endpoint, tactile_source, sensor_capacity=16,
                     tactile_max_age=.1, no_images=False, image_max_age=.5, pose_trace=False,
                     camera_mode='live', expected_video_features=None, expected_video_modality=None,
                     deferred_render_policy='immediate', collection_status=None, **kwargs):
            if deferred_render_policy not in ('immediate', 'manual'):
                raise ValueError('deferred_render_policy must be immediate or manual')
            if deferred_render_policy == 'manual' and (camera_mode != 'deferred' or tactile_source != 'mujoco_contact'):
                raise ValueError('manual rendering requires simulation with camera_mode=deferred')
            super().__init__(*args, **kwargs)
            self.collection_status = collection_status
            self._required_capture_identity = json.loads(os.environ.get(ROLLOVER_IDENTITY_ENV, 'null'))
            if (self._required_capture_identity is not None
                    and (not isinstance(self._required_capture_identity, dict)
                         or set(self._required_capture_identity) != {'scene', 'task'}
                         or any(not isinstance(value, str) or not value
                                for value in self._required_capture_identity.values()))):
                raise ValueError('Invalid collector rollover scene/task identity')
            self.tactile_source = tactile_source
            self.sensor_capacity = sensor_capacity
            self.tactile_max_age = tactile_max_age
            self.no_images = no_images; self.image_max_age = image_max_age
            self.deferred_render_policy = deferred_render_policy
            self.camera_names = [key.rsplit('.', 1)[-1] for key, spec in self.data_exporter.features.items()
                                 if spec['dtype'] in ('image', 'video')]
            self.camera_metadata = None
            self.capture_camera_client = None
            if tactile_source == 'mujoco_contact':
                self.capture_camera_client = CaptureCameraClient(
                    self._image_subscriber, max_age=image_max_age, enabled=not no_images,
                    diagnostics_path=self.data_exporter.meta.root/'meta/camera_client_latency.jsonl')
                self._image_subscriber = self.capture_camera_client
            self.state_receive_time = 0.; self.state_receive_monotonic = 0.
            self.packets = deque(maxlen=1024)
            self.tactile_context = zmq.Context()
            self.tactile_socket = self.tactile_context.socket(zmq.SUB)
            self.tactile_socket.setsockopt(zmq.SUBSCRIBE, b'dex3_tactile ')
            self.tactile_socket.setsockopt(zmq.LINGER, 0)
            self.tactile_socket.setsockopt(zmq.RCVHWM, 256)
            self.tactile_socket.connect(tactile_endpoint)
            self.simulation_epoch = None
            self.simulation_state = None
            self.simulation_running_since = 0.
            self._resume_reference_pending = False
            self._pause_frame_index = None
            self.teleop_required = True  # Keyboard simulations explicitly opt out in their status packets.
            self.pose_receive_monotonic = self.planner_receive_monotonic = 0.
            self.manager_receive_monotonic = 0.
            self.sonic_timing_monitor = TimingThresholdMonitor()
            self.latency_annotations = LatencyAnnotations(self.data_exporter, {
                'pose': 100., 'planner': 200., 'robot_state': 100., 'manager': 500.,
                'tactile': tactile_max_age * 1000, 'camera': image_max_age * 1000,
                'camera_stream': 'min(camera, max(100, 2500 / requested_fps))',
            })
            self.benchmark_links = BenchmarkEpisodeLinks(self.data_exporter)
            self.spatial_randomization_links = SpatialRandomizationEpisodeLinks(
                self.data_exporter, lambda: self.simulation_epoch)
            from g1_motion_quality_dataset import MotionQualityEpisodeLinks
            self.motion_quality_links = (MotionQualityEpisodeLinks(self.data_exporter)
                                         if tactile_source == 'mujoco_contact' else None)
            self.deferred_dataset = None
            self.deferred_episode_renderer = None
            self._deferred_rendering = False
            self._deferred_ignore_commands_until = 0.
            self._deferred_manager_neutral_needed = False
            if camera_mode == 'deferred':
                from g1_deferred_dataset import DeferredDatasetRecorder
                from g1_deferred_episode_capture import EpisodeRenderCoordinator
                self.deferred_dataset = DeferredDatasetRecorder(self.data_exporter,
                    expected_video_features=expected_video_features,
                    expected_video_modality=expected_video_modality,
                    max_state_age_s=tactile_max_age)
                self.deferred_episode_renderer = EpisodeRenderCoordinator(
                    self.data_exporter, self.deferred_dataset,
                    on_begin=self._deferred_render_begin, on_end=self._deferred_render_end,
                    render_policy=deferred_render_policy)
            self._frame_latency_sample = self._frame_tactile = None
            self.pose_trace = self.pose_observer = None
            self.last_pose_poll = None
            if pose_trace:
                from g1_pose_trace import TraceWriter, PoseArrivalObserver
                self.pose_trace = TraceWriter(self.data_exporter.meta.root/'meta/pose_timing.jsonl')
                endpoint = self._sonic_zmq_socket.getsockopt(zmq.LAST_ENDPOINT).decode()
                self.pose_observer = PoseArrivalObserver(endpoint, self.pose_trace)
                original_record = self.telemetry.record_value
                def record_stage(name, value):
                    original_record(name, value)
                    self.pose_trace.emit('collector_stage', stage=name, duration_ms=value*1000,
                                         start_mono_s=time.monotonic()-value)
                self.telemetry.record_value = record_stage
                print(f'Pose timing trace: {self.pose_trace.path}', flush=True)

        def _poll_sonic_zmq_messages(self):
            if self.pose_trace is None:
                return super()._poll_sonic_zmq_messages()
            start = time.monotonic()
            gap = None if self.last_pose_poll is None else (start-self.last_pose_poll)*1000
            self.last_pose_poll = start
            # Native telemetry holds the most recently completed duration per stage.
            stages = dict(self.telemetry.get_last_timing())
            try:
                return super()._poll_sonic_zmq_messages()
            finally:
                self.pose_trace.emit('collector_poll', start_mono_s=start, gap_ms=gap,
                    duration_ms=(time.monotonic()-start)*1000, recent_stage_seconds=stages)

        def _handle_pose_message(self, raw):
            start = time.monotonic()
            previous = self.latest_sonic_msg
            super()._handle_pose_message(raw)
            current = self.latest_sonic_msg
            repeated = (current is not None and previous is not None
                        and current.get('frame_index') is not None
                        and np.array_equal(current['frame_index'], previous.get('frame_index')))
            if (self.tactile_source == 'mujoco_contact' and self._resume_reference_pending
                    and current is not None and self._pause_frame_index is not None
                    and np.array_equal(current.get('frame_index'), self._pause_frame_index)):
                repeated = True
            if self.pose_trace is not None:
                from g1_pose_trace import pose_fields
                try:
                    fields = pose_fields(raw)
                except (ValueError, KeyError, TypeError, IndexError):
                    fields = {}
                self.pose_trace.emit('pose_received', receive_mono_s=start,
                    parse_ms=(time.monotonic()-start)*1000,
                    accepted=current is not previous and current is not None and not repeated,
                    repeated=bool(repeated), **fields)
            if current is previous or current is None:
                return
            # Repeated packets with a frozen frame index are not new tracking.
            if repeated:
                self.latest_sonic_msg = previous
                return
            self.pose_receive_monotonic = time.monotonic()

        def _handle_planner_message(self, raw):
            previous = self.latest_planner_msg
            super()._handle_planner_message(raw)
            if self.latest_planner_msg is not previous:
                self.planner_receive_monotonic = time.monotonic()

        def _handle_manager_state(self, raw):
            try:
                data = native.unpack_pose_message(raw, topic='manager_state')
                if int(data['stream_mode'].flat[0]) not in range(6):
                    return
            except (ValueError, KeyError, IndexError, TypeError):
                return
            super()._handle_manager_state(raw)
            self.manager_receive_monotonic = time.monotonic()
            if (getattr(self, '_deferred_rendering', False)
                    or getattr(self, '_deferred_manager_neutral_needed', False)):
                # Observe a neutral heartbeat after rendering before accepting
                # another edge event; these flags do not encode button levels.
                neutral = (not native.GrootDataCollector._extract_bool(data, 'toggle_data_collection')
                           and not native.GrootDataCollector._extract_bool(data, 'toggle_data_abort'))
                self._manager_toggle_dc = self._manager_toggle_da = False
                if (not getattr(self, '_deferred_rendering', False) and neutral
                        and time.monotonic() >= self._deferred_ignore_commands_until):
                    self._deferred_manager_neutral_needed = False

        def _discard_deferred_render_inputs(self):
            self._keyboard_listener.read_msg()
            self._manager_toggle_dc = self._manager_toggle_da = False
            # These sockets belong to this collector, not the running simulator.
            # Clear queued controls/state, including presses made while saving.
            for socket in (self._sonic_zmq_socket, self.tactile_socket):
                if socket is not None:
                    for _ in range(1024):
                        try:
                            socket.recv(zmq.NOBLOCK)
                        except zmq.Again:
                            break
            self._state_subscriber.get_msg(clear=True)
            self.packets.clear()
            self.obs_act_buffer.clear()
            self.latest_proprio_msg = self.latest_image_msg = None
            self.latest_sonic_msg = self.latest_planner_msg = None
            self.state_receive_time = self.state_receive_monotonic = 0.
            self.pose_receive_monotonic = self.planner_receive_monotonic = 0.
            self.manager_receive_monotonic = 0.
            self.current_stream_mode = 0
            self._initial_yaw = None
            self.sonic_timing_monitor.reset()
            self.deferred_dataset.candidate = self.deferred_dataset.prepared = None

        def _deferred_render_begin(self, episode_index):
            self._deferred_rendering = True
            self._discard_deferred_render_inputs()

        def _deferred_render_end(self, episode_index, result):
            try:
                self._discard_deferred_render_inputs()
            finally:
                self._deferred_ignore_commands_until = time.monotonic() + .25
                self._deferred_manager_neutral_needed = True
                self._deferred_rendering = False
            # Do not reset EpisodeState here: native save finalization still
            # owns its NEED_TO_SAVE -> IDLE transition after this callback.

        def _capture_failure(self, exc):
            record = dict(schema_version=1, error=f'{type(exc).__name__}: {exc}',
                          simulation_epoch=self.simulation_epoch,
                          episode_index=int(self.current_episode_index),
                          buffered_frames=int(self.data_exporter.episode_buffer.get('size', 0)),
                          updated_unix_s=time.time())
            print('采集已停止，数据未继续写入：' + record['error'], flush=True)
            atomic_json(self.data_exporter.meta.root/'meta/capture_error.json', record)
            if self.collection_status is not None:
                self.collection_status.record.update(recording_state='error',
                    collection_paused=True, capture_error=record['error'])
                self.collection_status._publish()

        def _check_manifest_boundary(self, packet):
            recorder = getattr(self, 'deferred_dataset', None)
            snapshot = packet.get('scene_snapshot')
            if recorder is None or not snapshot:
                return
            previous_digest = recorder.manifest_sha256
            digest = snapshot.get('manifest_sha256') if isinstance(snapshot, dict) else None
            if previous_digest == digest and previous_digest is not None:
                return
            required = getattr(self, '_required_capture_identity', None)
            if previous_digest is None and required is None:
                # The ordinary first binding is validated by the recorder.
                return
            previous = recorder.appearance_manifest
            expected = ({key: previous.get(key) for key in ('scene', 'task')}
                        if previous_digest is not None else required)
            try:
                manifest = verified_capture_manifest(packet, expected,
                    recorder.metadata['expected_camera_names'])
            except Exception as exc:
                self._capture_failure(exc)
                raise
            if previous_digest is None:
                return
            # Do not pass the new packet to any old-dataset observer: its
            # immutable manifest and episode bindings must remain untouched.
            episode = int(self.current_episode_index)
            count_at_boundary = int(self.data_exporter.episode_buffer.get('size', 0))
            if self._episode_state.get_state() == self._episode_state.RECORDING:
                # Honour a save/discard edge queued before the producer reset,
                # just as the ordinary simulation-epoch boundary does.
                if self._sonic_zmq_socket is not None:
                    for _ in range(256):
                        try:
                            raw = self._sonic_zmq_socket.recv(zmq.NOBLOCK)
                        except zmq.Again:
                            break
                        if raw.startswith(b'manager_state'):
                            self._handle_manager_state(raw)
                self._check_recording_commands()
            count = int(self.data_exporter.episode_buffer.get('size', 0))
            record = dict(schema_version=1, reason='verified_simulator_manifest_changed',
                previous_manifest_sha256=previous_digest, manifest_sha256=digest,
                manifest_path=snapshot['manifest_path'],
                identity={key: manifest[key] for key in ('scene', 'task')},
                previous_epoch=self.simulation_epoch,
                next_epoch=packet.get('simulation_epoch'),
                episode_index=episode, buffered_frames=count_at_boundary,
                previous_dataset=str(self.data_exporter.meta.root), updated_unix_s=time.time())
            auto_discarded = False
            if count:
                try:
                    # All installed save hooks run against the OLD manifest,
                    # including benchmark, quality, latency and state sealing.
                    if self._episode_state.get_state() == self._episode_state.NEED_TO_SAVE:
                        self._finalize_frame(time.monotonic())
                    else:
                        self.data_exporter.save_episode_as_discarded()
                        auto_discarded = True
                    if self.data_exporter.episode_buffer.get('size', 0):
                        raise RuntimeError('Episode save did not clear its buffer')
                except Exception as exc:
                    self._capture_failure(exc)
                    raise
            self._episode_state.reset_state()
            record['buffer_saved'] = bool(count_at_boundary)
            record['discarded'] = episode in self.data_exporter.meta.info.get('discarded_episode_indices', [])
            record['auto_discarded'] = auto_discarded
            atomic_json(self.data_exporter.meta.root/'meta/dataset_rollover.json', record)
            print(f'仿真会话已变化；原数据已封存（边界前缓冲 {count_at_boundary} 帧），'
                  + ('未保存片段已自动标记丢弃；' if auto_discarded else '') +
                  '采集器将自动切换到新的编号目录。', flush=True)
            raise DatasetRollover(record)

        def _simulation_status(self, packet):
            epoch=packet.get('simulation_epoch')
            if self.tactile_source!='mujoco_contact' or epoch is None:
                return
            expected_mode = 'deferred' if getattr(self, 'deferred_dataset', None) is not None else 'live'
            publisher_mode = packet.get('camera_mode', 'live')
            if publisher_mode != expected_mode:
                message = (f'Camera mode mismatch: collector={expected_mode}, publisher={publisher_mode}. '
                           'Start simulation and collector with the same --camera-mode.')
                if getattr(self, 'deferred_dataset', None) is not None:
                    self.deferred_dataset.error = message
                raise ValueError(message)
            self._check_manifest_boundary(packet)
            self.spatial_randomization_links.observe(packet)
            if getattr(self, 'motion_quality_links', None) is not None:
                self.motion_quality_links.observe(packet)
            if getattr(self, 'deferred_dataset', None) is not None:
                self.deferred_dataset.observe_packet(packet)
                if self.deferred_dataset.error:
                    exc = RuntimeError(self.deferred_dataset.error)
                    self._capture_failure(exc)
                    raise exc
            # Handle results BEFORE the duplicate-state early return and
            # before reset/discard. Repeated terminal heartbeats are idempotent.
            self.benchmark_links.observe(packet)
            state=packet.get('simulation_state','running')
            if state not in ('waiting','running','pose_paused','benchmark_finished',
                             'tracking_wait','resetting','stopped','failed'):
                raise ValueError(f'Unknown simulation capture state: {state}')
            self.teleop_required=bool(packet.get('teleop_required',self.teleop_required))
            if (epoch,state)==(self.simulation_epoch,self.simulation_state):
                self._publish_collection_boundary(packet, epoch, state)
                return
            previous=self.simulation_epoch
            pause_transition=(epoch==previous and
                (state=='pose_paused' and self.simulation_state=='running'
                 or state=='running' and self.simulation_state=='pose_paused'))
            result_hold=(epoch==previous and state=='benchmark_finished')
            recording_preserved=pause_transition or result_hold
            boundary=(previous is not None and epoch!=previous) or (state!='running' and not recording_preserved)
            episode=self.current_episode_index
            discarded=False
            auto_saved=False
            auto_discarded=False
            reset_boundary=(state=='resetting' or (previous is not None and epoch!=previous))
            if boundary and reset_boundary and self._episode_state.get_state()==self._episode_state.RECORDING:
                # State packets are polled before manager packets. Consume any
                # already-queued save/discard decision before the reset default.
                if self._sonic_zmq_socket is not None:
                    for _ in range(256):
                        try:raw=self._sonic_zmq_socket.recv(zmq.NOBLOCK)
                        except zmq.Again:break
                        if raw.startswith(b'manager_state'):
                            self._handle_manager_state(raw)
                self._check_recording_commands()
                discarded=episode in self.data_exporter.meta.info.get('discarded_episode_indices', [])
            if boundary:
                if self._episode_state.get_state()==self._episode_state.NEED_TO_SAVE:
                    # A save already requested before R remains a successful save.
                    self._finalize_frame(time.monotonic())
                elif self.data_exporter.episode_buffer.get('size',0):
                    # Reset/new epochs never turn an undecided recording into
                    # valid saved data. Retain the native discarded provenance,
                    # benchmark, quality and deferred-capture hooks.
                    self.data_exporter.save_episode_as_discarded()
                    discarded=True
                    auto_discarded=reset_boundary
                self._episode_state.reset_state()
                if previous is not None:
                    print(f'Simulation {state}: recording ended; wait for SONIC, then start a new episode'
                          + (' (unsaved episode automatically discarded before reset)' if auto_discarded else
                             ' (unfinished episode saved as discarded)' if discarded else ''),flush=True)
            if pause_transition and state=='pose_paused':
                pose=self.latest_sonic_msg or {}
                self._pause_frame_index=pose.get('frame_index')
                if self._pause_frame_index is not None:
                    self._pause_frame_index=self._pause_frame_index.copy()
                print('Simulation pose paused: recording held; tap Menu again to continue the same episode', flush=True)
            elif pause_transition:
                print('Simulation pose resumed: waiting for fresh streams; recording will continue automatically', flush=True)
            elif result_hold:
                print('Benchmark finished: recording held; left Grip+A saves, left Grip+B discards; '
                      'R/reset automatically discards unsaved recording', flush=True)
            else:
                self._pause_frame_index=None
            self._resume_reference_pending=pause_transition and state=='running'
            self.simulation_epoch=epoch;self.simulation_state=state
            if self.capture_camera_client is not None:
                self.capture_camera_client.set_active(state == 'running')
            self.simulation_running_since=float(packet['source_unix_s']) if state=='running' else float('inf')
            # Reject old sensor / action snapshots carried across a DDS reconnect.
            self.packets.clear();self.obs_act_buffer.clear()
            self.latest_proprio_msg=self.latest_image_msg=None
            self.latest_sonic_msg=self.latest_planner_msg=None
            self.state_receive_time=self.state_receive_monotonic=0.
            if not recording_preserved:
                self._initial_yaw=None
                self._manager_toggle_dc=self._manager_toggle_da=False
            self.current_stream_mode=0
            self.pose_receive_monotonic=self.planner_receive_monotonic=self.manager_receive_monotonic=0.
            self.sonic_timing_monitor.reset()
            if pause_transition and state=='running':
                # Native polls SONIC after this callback. Drop old action
                # snapshots, but retain one-shot save/discard button events.
                if self._sonic_zmq_socket is not None:
                    for _ in range(256):
                        try:raw=self._sonic_zmq_socket.recv(zmq.NOBLOCK)
                        except zmq.Again:break
                        if raw.startswith(b'manager_state'):
                            self._handle_manager_state(raw)
                # A queued heartbeat cannot establish freshness for resuming.
                self.current_stream_mode=0
                self.manager_receive_monotonic=0.
                self._state_subscriber.get_msg(clear=True)
            event=dict(epoch=epoch,state=state,source_unix_s=packet['source_unix_s'],
                       previous_epoch=previous,episode_index=episode,discarded=discarded,auto_saved=auto_saved,
                       auto_discarded=auto_discarded,
                       recording_preserved=recording_preserved)
            with open(self.data_exporter.meta.root/'meta/simulation_sessions.jsonl','a') as stream:
                stream.write(json.dumps(event)+'\n')
            self._publish_collection_boundary(packet, epoch, state)

        def _publish_collection_boundary(self, packet, epoch, state):
            if self.collection_status is not None:
                self.collection_status.boundary(
                    epoch, state, self.current_episode_index, packet.get('sonic_init_done'),
                    collection_paused=state != 'running' or self._resume_reference_pending,
                    scene=packet.get('collection_scene'), task=packet.get('collection_task'),
                    appearance_profile=packet.get('collection_appearance_profile'))

        def _poll_state_zmq(self):
            old = self.latest_proprio_msg
            super()._poll_state_zmq()
            if self.latest_proprio_msg is not old:
                self.state_receive_time = time.time()
                self.state_receive_monotonic = time.monotonic()
            for _ in range(256):
                try:
                    raw = self.tactile_socket.recv(zmq.NOBLOCK)
                except zmq.Again:
                    break
                packet = json.loads(raw[len(b'dex3_tactile '):])
                if packet.get('source') != self.tactile_source:
                    raise ValueError(f'Wrong tactile source {packet.get("source")!r}; expected {self.tactile_source}')
                self._simulation_status(packet)
                if packet.get('kind')=='simulation_state':
                    continue
                cameras = packet.get('camera_metadata')
                if cameras and self.camera_names:
                    selected = {key: cameras[key] for key in self.camera_names if key in cameras}
                    if len(selected) != len(self.camera_names):
                        raise ValueError(f'Required cameras {self.camera_names} missing from publisher: {list(cameras)}')
                    if self.camera_metadata is None:
                        self.camera_metadata = selected
                        (self.data_exporter.meta.root / 'meta' / 'cameras.json').write_text(json.dumps(selected, indent=2))
                    elif selected != self.camera_metadata:
                        raise ValueError('Camera configuration changed during this dataset; start a new dataset')
                    if self.capture_camera_client is not None:
                        self.capture_camera_client.configure(selected)
                self.packets.append(packet)

        def _check_recording_commands(self):
            if (getattr(self, '_deferred_rendering', False)
                    or time.monotonic() < getattr(self, '_deferred_ignore_commands_until', 0.)):
                self._keyboard_listener.read_msg()
                self._manager_toggle_dc = self._manager_toggle_da = False
                return
            paused_recording=(self.tactile_source=='mujoco_contact'
                              and self.simulation_state in ('pose_paused','benchmark_finished')
                              and self._episode_state.get_state()==self._episode_state.RECORDING)
            if self.simulation_state is not None and self.simulation_state!='running' and not paused_recording:
                self._keyboard_listener.read_msg()
                self._manager_toggle_dc=self._manager_toggle_da=False
                return
            previous = self._episode_state.get_state()
            result = super()._check_recording_commands()
            if self.collection_status is not None:
                self.collection_status.recording(self._episode_state.get_state(), self.current_episode_index)
            if previous != self._episode_state.RECORDING and self._episode_state.get_state() == self._episode_state.RECORDING:
                self.latency_annotations.begin(self.current_episode_index)
            return result

        def _add_data_frame(self):
            recording = self._episode_state.get_state() == self._episode_state.RECORDING
            episode = self.current_episode_index
            frame_index = self.data_exporter.episode_buffer.get('size', 0)
            self._frame_latency_sample = self._frame_tactile = None
            result = self._append_capture_frame()
            manual_wait=(self.tactile_source=='mujoco_contact' and
                         (self.simulation_state in ('pose_paused','benchmark_finished')
                          or self._resume_reference_pending))
            if recording and not manual_wait:
                appended = self.data_exporter.episode_buffer.get('size', 0) > frame_index
                if self.tactile_source == 'mujoco_contact':
                    self.benchmark_links.frame(episode, appended, self.simulation_epoch)
                    quality_time = (self._frame_tactile or {}).get('observation.tactile.sim_time_s')
                    if getattr(self, 'motion_quality_links', None) is not None:
                        self.motion_quality_links.frame(episode, appended, self.simulation_epoch,
                            float(quality_time[0]) if quality_time is not None else None)
                sample = self._frame_latency_sample
                if sample is None:
                    sample = latency_sample(self)
                self.latency_annotations.observe(episode, frame_index, appended, sample,
                                                 self.simulation_epoch, int(self.current_stream_mode))
            return result

        def _append_capture_frame(self):
            # Finish an already-requested save even if a sensor then disappears.
            if self._episode_state.get_state() == self._episode_state.NEED_TO_SAVE:
                return self._finalize_frame(time.monotonic())
            if self.no_images:
                self.latest_image_msg = {'images': {}, 'timestamps': {}}
            # Session boundaries still reject snapshots from a previous scene.
            if self.tactile_source == 'mujoco_contact':
                if self.simulation_state != 'running' or self.state_receive_time < self.simulation_running_since:
                    return False
            if getattr(self, 'deferred_dataset', None) is not None and self._episode_state.get_state() == self._episode_state.RECORDING:
                if self.deferred_dataset.error:
                    exc = RuntimeError(self.deferred_dataset.error)
                    self._capture_failure(exc)
                    raise exc
                if not self.deferred_dataset.prepare(self.simulation_epoch, self.current_episode_index,
                        int(self.data_exporter.episode_buffer.get('size', 0))):
                    return False
            # Before the quality-stop policy, unavailable cameras only skipped
            # a frame. Keep the recording open so it resumes with fresh images.
            cameras = self.latest_image_msg or {}
            now = time.time()
            for name in self.camera_names:
                stamp = cameras.get('timestamps', {}).get(name, 0.)
                if (name not in cameras.get('images', {}) or not 0 <= now - stamp <= self.image_max_age
                        or stamp < self.simulation_running_since):
                    return False
            if self.tactile_source == 'mujoco_contact' and self._resume_reference_pending:
                # A deliberate pause is not an episode boundary. Resume only
                # once fresh state, images and the selected SONIC reference
                # have arrived, rather than writing native zero fallbacks.
                if self.latest_proprio_msg is None or not 0 <= time.monotonic()-self.state_receive_monotonic <= .1:
                    return False
                if self.teleop_required:
                    if not 0 <= time.monotonic()-self.manager_receive_monotonic <= .5:
                        return False
                    mode=self.current_stream_mode
                    if mode==1:
                        reference=self.latest_sonic_msg; limit=.1
                    elif mode in (2,3,5):
                        reference=self.latest_planner_msg; limit=.2
                    else:
                        return False
                    stamp=(reference or {}).get('receive_timestamp',0.)
                    if stamp < self.simulation_running_since or not 0 <= now-stamp <= limit:
                        return False
                self._resume_reference_pending=False
                self._pause_frame_index=None
                if self.collection_status is not None:
                    self.collection_status.paused(False)
            return super()._add_data_frame()

        def _add_cpp_state_features(self, frame_data, proprio):
            super()._add_cpp_state_features(frame_data, proprio)
            self._frame_tactile = tactile_frame(self.packets, self.state_receive_time,
                self.tactile_source, self.sensor_capacity, self.tactile_max_age)
            frame_data.update(self._frame_tactile)
            frame_data['observation.capture.state_receive_unix_s'] = np.array([self.state_receive_time], dtype=np.float64)
            frame_data['observation.capture.camera_capture_unix_s'] = np.array([
                self.latest_image_msg.get('timestamps', {}).get('ego_view', -1.)], dtype=np.float64)
            for name in self.camera_names:
                frame_data[f'observation.capture.{name}_capture_unix_s'] = np.array([
                    self.latest_image_msg.get('timestamps', {}).get(name, -1.)], dtype=np.float64)
            frame_data['observation.capture.frame_unix_s'] = np.array([time.time()], dtype=np.float64)

        def _add_sonic_pose_features(self, frame_data):
            mode = self.current_stream_mode
            # The installed exporter only handles planner mode 5, while this
            # SONIC manager also uses 2/3 for planner/frozen-upper-body modes.
            if mode in (2, 3):
                self.current_stream_mode = 5
            try:
                latency = super()._add_sonic_pose_features(frame_data)
            finally:
                self.current_stream_mode = mode
            frame_data['teleop.stream_mode'] = np.array([mode], dtype=np.int32)
            self._frame_latency_sample = latency_sample(self, self._frame_tactile, latency)
            return latency

        def save_and_cleanup(self):
            # Unfinished / failed captures must never be silently labelled successful.
            try:
                if self.data_exporter.episode_buffer.get('size', 0):
                    self.data_exporter.save_episode_as_discarded()
            finally:
                if getattr(self, 'motion_quality_links', None) is not None:
                    self.motion_quality_links.close()
                if self.pose_observer is not None:self.pose_observer.close()
                if self.pose_trace is not None:self.pose_trace.close()
                self.tactile_socket.close(); self.tactile_context.term()
                try:
                    super().save_and_cleanup()
                finally:
                    try:
                        self._image_subscriber.close()
                        self._keyboard_listener.close()
                    finally:
                        if getattr(self, 'deferred_dataset', None) is not None:
                            self.deferred_dataset.close()
                            if self.deferred_episode_renderer is not None:
                                self.deferred_episode_renderer.close()
                            if self.deferred_dataset.error:
                                print('原始采集存在错误，不能声明 RGB 完成；详情：'
                                      + str(self.data_exporter.meta.root/'meta/deferred_render.json'), flush=True)
                            else:
                                if self.deferred_render_policy == 'manual':
                                    print('数采会话已结束（仅采集 manual）；状态与元数据已封存，'
                                          '退出时不启动Isaac，RGB仍待手动渲染：'
                                          + str(self.data_exporter.meta.root), flush=True)
                                else:
                                    print('数采会话已结束；逐条渲染状态和视频保存在原数据目录：'
                                          + str(self.data_exporter.meta.root), flush=True)

    return TactileCollector


def extended_schema(native, model, capacity, no_images=False, wrist_cameras=False, deferred=False):
    features = native.get_features_sonic_vla(model)
    modality = native.get_modality_config_sonic_vla(model)
    if wrist_cameras:
        features.update(native.get_wrist_camera_features())
        for key, value in native.get_wrist_camera_modality_config().items():
            modality[key].update(value)
    if no_images:
        features = {k: v for k, v in features.items() if v['dtype'] not in ('image', 'video')}
        modality['video'] = {}
    extra = tactile_features(capacity)
    if deferred:
        from g1_deferred_dataset import SCENE_FEATURES
        extra.update(copy.deepcopy(SCENE_FEATURES))
    # Installed LeRobot treats every feature containing 'image' as RGB stats.
    for name in ('state_receive_unix_s', 'camera_capture_unix_s', 'frame_unix_s'):
        extra['observation.capture.' + name] = {'dtype': 'float64', 'shape': (1,), 'names': None}
    for key, spec in features.items():
        if spec['dtype'] in ('image', 'video'):
            name = key.rsplit('.', 1)[-1]
            extra[f'observation.capture.{name}_capture_unix_s'] = {'dtype': 'float64', 'shape': (1,), 'names': None}
    if deferred:
        for name in ('ego_view', 'left_wrist', 'right_wrist'):
            extra[f'observation.capture.{name}_capture_unix_s'] = {'dtype': 'float64', 'shape': (1,), 'names': None}
    features.update(extra)
    for name, spec in extra.items():
        modality['state'][name.removeprefix('observation.').replace('.', '_')] = {
            'start': 0, 'end': spec['shape'][0], 'original_key': name}
    return features, modality


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sonic-root', type=Path, default=Path(os.environ.get('SONIC_ROOT', ROOT)))
    parser.add_argument('--source', choices=['sim', 'real'], default='sim')
    parser.add_argument('--dataset-name', default=datetime.now().strftime('%Y-%m-%d-%H-%M-%S'))
    parser.add_argument('--existing-dataset', choices=['new', 'error'], default='new',
                        help='If the name exists, default to a new numbered session; never overwrite or append')
    parser.add_argument('--root-output-dir', type=Path, default=Path(__file__).parent / 'datasets')
    parser.add_argument('--task-prompt', default='Dex3 manipulation')
    parser.add_argument('--frequency', type=int, default=50)
    parser.add_argument('--camera-host', default='127.0.0.1')
    parser.add_argument('--camera-port', type=int)
    parser.add_argument('--sonic-zmq-host', default='127.0.0.1')
    parser.add_argument('--sonic-zmq-port', type=int)
    parser.add_argument('--state-zmq-host', default='127.0.0.1')
    parser.add_argument('--state-zmq-port', type=int)
    parser.add_argument('--robot-config-timeout', type=float, default=0,
                        help='Seconds to wait for SONIC robot_config; 0 waits until the next calibration')
    parser.add_argument('--tactile-endpoint', default='tcp://127.0.0.1:15558')
    parser.add_argument('--tactile-max-age', type=float, default=.1)
    parser.add_argument('--image-max-age', type=float, default=.5)
    parser.add_argument('--sensor-capacity', type=int, default=16)
    parser.add_argument('--no-images', action='store_true', help='State/tactile-only diagnostic dataset')
    parser.add_argument('--camera-mode', choices=('live', 'deferred'), default='live',
                        help='deferred renders each saved episode into the same dataset; the simulation stays open')
    parser.add_argument('--deferred-render-policy', choices=('immediate', 'manual'), default='immediate',
                        help='deferred only: immediate renders after each save (default); manual only records states, with no renderer at save or exit')
    parser.add_argument('--record-wrist-cameras', action=argparse.BooleanOptionalAction, default=None,
                        help='Default: enabled for sim, disabled for real; saves both wrists in addition to ego_view')
    parser.add_argument('--text-to-speech', action='store_true')
    parser.add_argument('--capture-metadata', type=Path, help='Optional RoboCasa provenance.json to embed')
    parser.add_argument('--pose-trace', action='store_true', help='Log pose arrivals and collector timing for diagnosis')
    args = parser.parse_args()
    if args.deferred_render_policy == 'manual' and (args.source != 'sim' or args.camera_mode != 'deferred'):
        parser.error('--deferred-render-policy manual requires --source sim --camera-mode deferred')
    if args.camera_mode == 'deferred' and (args.source != 'sim' or args.no_images):
        parser.error('--camera-mode deferred requires --source sim and conflicts with --no-images')
    if args.camera_mode == 'deferred' and args.record_wrist_cameras is False:
        parser.error('--camera-mode deferred preserves all three cameras; omit --no-record-wrist-cameras')
    if not 1 <= args.sensor_capacity <= 128 or args.frequency <= 0 or args.tactile_max_age <= 0 or args.image_max_age <= 0:
        parser.error('Invalid capacity, frequency or freshness threshold')
    if args.no_images and args.record_wrist_cameras:
        parser.error('--no-images conflicts with --record-wrist-cameras')
    if args.record_wrist_cameras is None:
        args.record_wrist_cameras = args.source == 'sim' and not args.no_images
    if Path(args.dataset_name).name != args.dataset_name or args.dataset_name in ('.', '..'):
        parser.error('--dataset-name must be one directory name')
    destination = args.root_output_dir / args.dataset_name
    if args.existing_dataset == 'error' and (destination.exists() or destination.is_symlink()):
        parser.error(f'Dataset exists: {destination}; choose a new name to avoid schema mixing')
    base = 15555 if args.source == 'sim' else 5555
    identity = collector_stream_identity(args.source, args.sonic_zmq_host, args.sonic_zmq_port or base + 1,
                                         args.state_zmq_host, args.state_zmq_port or base + 2)
    try:
        stream_lock = CollectorStreamLock(identity, dataset_name=args.dataset_name)
    except RuntimeError as exc:
        parser.error(str(exc))
    with stream_lock:
        peer = existing_collector(identity)
        if peer is not None:
            parser.error(f'同一数据流已有采集器运行（PID {peer}）；'
                         '请使用当前采集器保存数据，勿重复启动。')
        run_collector(args, destination, base)


def run_collector(args, destination, base):
    sys.path.insert(0, str(args.sonic_root))
    import gear_sonic.scripts.run_data_exporter as native
    model = native.get_g1_robot_model()
    deferred = args.camera_mode == 'deferred'
    expected_video_features = expected_video_modality = None
    if deferred:
        expected_features, expected_modality = extended_schema(native, model, args.sensor_capacity, False, True)
        expected_video_features = {key: value for key, value in expected_features.items()
                                   if value['dtype'] in ('video', 'image')}
        expected_video_modality = expected_modality['video']
    internal_no_images = args.no_images or deferred
    features, modality = extended_schema(native, model, args.sensor_capacity, internal_no_images,
                                        args.record_wrist_cameras, deferred=deferred)
    state_port = args.state_zmq_port or base + 2
    robot_config = native.poll_robot_config_zmq(args.state_zmq_host, state_port, args.robot_config_timeout)
    metadata = tactile_metadata(args.sensor_capacity)
    metadata.update(source=args.source, max_age_s=args.tactile_max_age,
                    camera_max_age_s=args.image_max_age, no_images=internal_no_images,
                    camera_mode=args.camera_mode, rgb_available=False if deferred else not args.no_images,
                    deferred_render_policy=args.deferred_render_policy if deferred else None,
                    pose_trace=args.pose_trace,
                    capture_quality={'policy':'continue episode; native teleop fallback; tactile validity masks; skip unavailable camera frames',
                                     'auto_discard_on_stale':False,
                                     'undecided_on_simulation_reset':'discard',
                                     'terminal_hold_decision':'left Grip+A saves; left Grip+B discards',
                                     'pose_zero_after_s':.1,'planner_zero_after_s':.2},
                    latency_annotations={'path':'latency_annotations/episode_{episode_index:06d}.json',
                                         'frame_index_base':0,'time_reference':'video frame_index / dataset fps',
                                         'write_on':'episode save, including discarded episodes'},
                    camera_views=[key.rsplit('.', 1)[-1] for key, spec in
                                  (expected_video_features if deferred else features).items()
                                  if spec['dtype'] in ('image', 'video')])
    if deferred:
        metadata['camera_timestamp_semantics'] = 'planned RGB scene source time; actual render wall time is recorded offline'
        print('延后RGB策略：' + ('manual，仅采集状态与元数据；保存和退出均不启动Isaac，可以连续采集。'
              if args.deferred_render_policy == 'manual' else
              'immediate，每条保存后立即渲染；渲染期间暂停开始下一条录制。'), flush=True)
    if args.capture_metadata:
        metadata['robocasa_provenance'] = json.loads(args.capture_metadata.read_text())
    exporter = create_session_exporter(native, destination, existing=args.existing_dataset, fps=args.frequency,
        features=features, modality_config=modality, task=args.task_prompt,
        script_config={**robot_config, 'record_wrist_cameras': args.record_wrist_cameras,
                       'deferred_render_policy': args.deferred_render_policy if deferred else None,
                       'dex3_tactile': metadata})
    destination = exporter.root
    collection_status = track_collection_status(exporter)
    rollover = None
    try:
        (destination / 'meta' / 'tactile.json').write_text(json.dumps(metadata, indent=2))
        collector = collector_class(native)(frequency=args.frequency, data_exporter=exporter, robot_model=model,
            camera_host=args.camera_host, camera_port=args.camera_port or base,
            text_to_speech=native.TextToSpeech() if args.text_to_speech else None,
            sonic_data_zmq_host=args.sonic_zmq_host, sonic_data_zmq_port=args.sonic_zmq_port or base + 1,
            state_zmq_host=args.state_zmq_host, state_zmq_port=state_port,
            tactile_endpoint=args.tactile_endpoint,
            tactile_source='mujoco_contact' if args.source == 'sim' else 'dex3_dds',
            sensor_capacity=args.sensor_capacity, tactile_max_age=args.tactile_max_age,
            no_images=internal_no_images, image_max_age=args.image_max_age, pose_trace=args.pose_trace,
            camera_mode=args.camera_mode, expected_video_features=expected_video_features,
            expected_video_modality=expected_video_modality,
            deferred_render_policy=args.deferred_render_policy,
            collection_status=collection_status)
        def stop(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, stop)
        collector.run()
    except DatasetRollover as exc:
        # Native run() has completed its finally cleanup and sealed the old
        # recorder. exec preserves the collector PID and terminal ownership.
        rollover = exc.record
    except Exception as exc:
        # Native cleanup may have successfully saved a final buffer and changed
        # status to "finished". Keep the reason capture stopped visible.
        collection_status.record.update(recording_state='error', collection_paused=True,
            capture_error=f'{type(exc).__name__}: {exc}')
        collection_status._publish()
        raise
    finally:
        collection_status.close()
    if rollover is not None:
        environment = dict(os.environ)
        environment[ROLLOVER_IDENTITY_ENV] = json.dumps(rollover['identity'])
        command = rollover_command(sys.argv)
        try:
            os.execvpe(command[0], command, environment)
        except Exception as exc:
            print(f'自动切换采集目录失败：{type(exc).__name__}: {exc}；'
                  '之前的数据已保存在 ' + rollover['previous_dataset'], flush=True)
            raise


if __name__ == '__main__':
    main()
