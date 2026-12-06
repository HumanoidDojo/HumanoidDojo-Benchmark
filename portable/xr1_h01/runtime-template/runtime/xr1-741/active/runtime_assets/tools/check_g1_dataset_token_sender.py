"""Read-only schema and loopback transport checks; never launch SONIC."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import socket
import sys
import tempfile
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from g1_dataset_token_sender import DatasetTokenSender, FEATURE_WIDTHS


def decode(raw, topic, header_size):
    assert raw.startswith(topic)
    header = json.loads(raw[len(topic):len(topic) + header_size].rstrip(b'\0'))
    payload = memoryview(raw)[len(topic) + header_size:]
    result, offset = {}, 0
    types = {'f32': '<f4', 'i64': '<i8', 'u8': 'u1'}
    for field in header['fields']:
        dtype = np.dtype(types[field['dtype']])
        size = int(np.prod(field['shape'])) * dtype.itemsize
        result[field['name']] = np.frombuffer(payload[offset:offset + size], dtype=dtype).reshape(field['shape']).copy()
        offset += size
    assert offset == len(payload)
    return header, result


def write_dataset(root, *, episode=3, fps=50, values=None, info_change=None):
    info = {'fps': fps, 'chunks_size': 2,
            'data_path': 'data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet',
            'features': {name: {'dtype': 'float32', 'shape': [width]} for name, width in FEATURE_WIDTHS.items()}}
    data = {name: (np.arange(5 * width).reshape(5, width) / 100).tolist()
            for name, width in FEATURE_WIDTHS.items()}
    data.update(timestamp=np.arange(5, dtype=np.float32) / fps,
                frame_index=np.arange(5), episode_index=np.full(5, episode))
    if values:
        data.update(values)
    if info_change:
        info.update(info_change)
    (root / 'meta').mkdir(parents=True, exist_ok=True)
    (root / 'meta/info.json').write_text(json.dumps(info))
    path = root / f'data/chunk-{episode // 2:03d}/episode_{episode:06d}.parquet'
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(data), path)
    return path


def free_port():
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sonic-root', type=Path, default=Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl'))
    parser.add_argument('--deps', type=Path, default=Path('/home/wbc/projects/robocasa/artifacts/retail_sonic_token_replay_20261126/deps'))
    parser.add_argument('--output-dir', type=Path, default=Path('/home/wbc/projects/humanoidbench/artifacts/dataset_token_sender_20261126'))
    args = parser.parse_args()
    sys.path.insert(0, str(args.deps))
    import zmq
    checks = []
    with tempfile.TemporaryDirectory(prefix='g1-token-sender-check-') as temporary:
        base = Path(temporary)
        good = base / 'good'
        parquet = write_dataset(good)
        source_hash = hashlib.sha256(parquet.read_bytes()).hexdigest()
        sender = DatasetTokenSender(good, 3, args.sonic_root, free_port())
        assert sender.tokens.shape == (5, 64) and sender.left.shape == sender.right.shape == (5, 7)
        assert sender.fps == sender.source_fps == sender.publish_fps == 50.
        assert sender.duration_s == .1 and sender.sha256 == source_hash
        assert not sender.tokens.flags.writeable and not sender.left.flags.writeable and not sender.right.flags.writeable
        header_size = sender._wire.HEADER_SIZE
        header, packet = decode(sender.packet(2, 123), b'pose', header_size)
        assert header['v'] == 4 and header['count'] == 1 and header['endian'] == 'le'
        np.testing.assert_array_equal(packet['token_state'], sender.tokens[2:3])
        np.testing.assert_array_equal(packet['left_hand_joints'], sender.left[2:3])
        np.testing.assert_array_equal(packet['right_hand_joints'], sender.right[2:3])
        assert packet['frame_index'].shape == (1,) and packet['frame_index'][0] == 123
        _, command = decode(sender.command_packet(start=True), b'command', header_size)
        assert [int(command[key][0]) for key in ('start', 'stop', 'planner')] == [1, 0, 0]
        checks.append('chunked_episode_loader_and_native_v4_wire_schema')
        invalid = {
            'wrong_fps': ({}, {'fps': 49}),
            'wrong_metadata_shape': ({}, {'features': {**copy.deepcopy(json.loads((good / 'meta/info.json').read_text())['features']),
                                                     'action.motion_token': {'dtype': 'float32', 'shape': [63]}}}),
            'ragged_token': ({'action.motion_token': [[0.] * 64] * 4 + [[0.] * 63]}, {}),
            'nan_token': ({'action.motion_token': [[float('nan')] * 64] * 5}, {}),
            'overflow_token': ({'action.motion_token': [[1e100] * 64] * 5}, {}),
            'null_hand': ({'teleop.left_hand_joints': [[None] * 7] * 5}, {}),
            'wrong_hand_shape': ({'teleop.right_hand_joints': [[0.] * 6] * 5}, {}),
            'missing_frame': ({'frame_index': [0, 1, 3, 4, 5]}, {}),
            'wrong_episode': ({'episode_index': [3, 3, 2, 3, 3]}, {}),
            'jittered_timestamp': ({'timestamp': [0., .02, .041, .06, .08]}, {}),
            'offset_timestamp': ({'timestamp': [.01, .03, .05, .07, .09]}, {}),
            'outside_dataset': ({}, {'data_path': '../episode_{episode_index:06d}.parquet'}),
        }
        for name, (values, info_change) in invalid.items():
            folder = base / name
            write_dataset(folder, values=values, info_change=info_change)
            try:
                DatasetTokenSender(folder, 3, args.sonic_root, free_port())
            except (ValueError, FileNotFoundError, pa.ArrowInvalid):
                pass
            else:
                raise AssertionError(f'Invalid dataset accepted: {name}')
        checks.append('twelve_invalid_fps_shape_finite_index_timing_and_path_cases_rejected')
        good30 = base / 'good30'
        parquet30 = write_dataset(good30, fps=30)
        source30_hash = hashlib.sha256(parquet30.read_bytes()).hexdigest()
        sender30 = DatasetTokenSender(good30, 3, args.sonic_root, free_port(), expected_fps=30)
        assert sender30.fps == sender30.source_fps == 30. and sender30.publish_fps == 50.
        assert sender30.duration_s == 5 / 30 and sender30.last_timestamp_s == float(np.float32(4 / 30))
        assert sender30.sha256 == source30_hash
        np.testing.assert_array_equal(sender30.tokens, sender.tokens)
        np.testing.assert_array_equal(sender30.left, sender.left)
        np.testing.assert_array_equal(sender30.right, sender.right)
        for index in range(sender30.frame_count):
            _, packet30 = decode(sender30.packet(index, index), b'pose', header_size)
            np.testing.assert_array_equal(packet30['token_state'], sender30.tokens[index:index + 1])
            np.testing.assert_array_equal(packet30['left_hand_joints'], sender30.left[index:index + 1])
            np.testing.assert_array_equal(packet30['right_hand_joints'], sender30.right[index:index + 1])
        checks.append('explicit_30hz_source_accepted_with_source_duration_and_uninterpolated_v4_packets')
        wrong_grid30 = base / 'wrong_grid30'
        write_dataset(wrong_grid30, fps=30, values={'timestamp': np.arange(5, dtype=np.float64) / 50})
        jitter30 = base / 'jitter30'
        write_dataset(jitter30, fps=30, values={'timestamp': [0., 1 / 30, 2 / 30 + .001, .1, 4 / 30]})
        nan30 = base / 'nan30'
        write_dataset(nan30, fps=30, values={'teleop.left_hand_joints': [[float('nan')] * 7] * 5})
        shape30 = base / 'shape30'
        write_dataset(shape30, fps=30, values={'action.motion_token': [[0.] * 63] * 5})
        unsupported = base / 'unsupported'
        write_dataset(unsupported, fps=25)
        for folder, kwargs in [
            (good30, {}),  # Default remains a strict 50 Hz contract.
            (good, {'expected_fps': 30}),
            (unsupported, {'expected_fps': 25}),
            (unsupported, {'expected_fps': 30}),
            (good, {'expected_fps': True}),
            (good, {'expected_fps': float('nan')}),
            *[(folder, {'expected_fps': 30}) for folder in (wrong_grid30, jitter30, nan30, shape30)],
        ]:
            try:
                DatasetTokenSender(folder, 3, args.sonic_root, free_port(), **kwargs)
            except ValueError:
                pass
            else:
                raise AssertionError(f'Unsupported source/rate/grid/values accepted: {folder}, {kwargs}')
        checks.append('default_50hz_contract_unsupported_rates_and_invalid_30hz_grid_shape_finite_values_rejected')
        context = zmq.Context()
        subscriber = context.socket(zmq.SUB)
        subscriber.setsockopt(zmq.LINGER, 0)
        subscriber.setsockopt(zmq.SUBSCRIBE, b'')
        subscriber.connect(sender.endpoint)
        sender.start()
        received = []

        def collect(seconds):
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                if subscriber.poll(timeout=max(1, min(20, int((deadline - time.monotonic()) * 1000)))):
                    raw = subscriber.recv()
                    if raw.startswith(b'pose'):
                        head, message = decode(raw, b'pose', header_size)
                        received.append(('pose', int(message['frame_index'][0]), message['token_state'][0].copy()))
                    else:
                        _, message = decode(raw, b'command', header_size)
                        received.append(('command', int(message['start'][0]), None))

        collect(.5)
        assert any(row[0] == 'command' and row[1] == 1 for row in received)
        poses = [row for row in received if row[0] == 'pose']
        assert len(poses) >= 3 and all(np.array_equal(row[2], sender.tokens[0]) for row in poses)
        assert all(a[1] < b[1] for a, b in zip(poses, poses[1:]))
        checks.append('bootstrap_repeats_first_data_frame_and_start_with_increasing_transport_indices')
        for index in range(sender.frame_count):
            acknowledgement = sender.publish_frame(index)
            assert acknowledgement['acknowledged'] and acknowledgement['data_frame'] == index
            collect(.025)
            assert any(row[0] == 'pose' and np.array_equal(row[2], sender.tokens[index]) for row in received)
        before = len(received)
        collect(.1)
        assert all(np.array_equal(row[2], sender.tokens[4]) for row in received[before:] if row[0] == 'pose')
        snapshot = sender.snapshot()
        assert snapshot['unique_data_frames_published'] == 5 and snapshot['selection_requests'] == 5
        assert not snapshot['bootstrap'] and not snapshot['exceptions']
        checks.append('acknowledged_explicit_frames_not_skipped_and_wall_time_does_not_advance_selection')
        begin = time.monotonic()
        sender.close()
        sender.close()
        assert time.monotonic() - begin < 1. and sender.snapshot()['state'] == 'closed'
        subscriber.close(linger=0)
        context.term()
        assert hashlib.sha256(parquet.read_bytes()).hexdigest() == source_hash
        checks.append('bounded_idempotent_owner_thread_close_and_dataset_unchanged')
        context = zmq.Context()
        subscriber = context.socket(zmq.SUB)
        subscriber.setsockopt(zmq.LINGER, 0)
        subscriber.setsockopt(zmq.SUBSCRIBE, b'')
        subscriber.connect(sender30.endpoint)
        received = []
        sender30.start()
        collect(.2)
        native_steps = (sender30.frame_count * 50 + 29) // 30
        selected_frames = [step * 30 // 50 for step in range(native_steps)]
        assert selected_frames == [0, 0, 1, 1, 2, 3, 3, 4, 4]
        for index in selected_frames:
            ack = sender30.publish_frame(index)
            assert ack['acknowledged'] and ack['data_frame'] == index
            before = len(received)
            collect(.025)
            assert any(row[0] == 'pose' and np.array_equal(row[2], sender30.tokens[index])
                       for row in received[before:])
        snapshot30 = sender30.snapshot()
        assert snapshot30['fps'] == snapshot30['source_fps'] == 30.
        assert snapshot30['publish_fps'] == 50. and snapshot30['duration_s'] == 5 / 30
        assert snapshot30['unique_data_frames_published'] == 5
        assert snapshot30['selection_requests'] == len(selected_frames) and not snapshot30['exceptions']
        sender30.close()
        subscriber.close(linger=0)
        context.term()
        assert hashlib.sha256(parquet30.read_bytes()).hexdigest() == source30_hash
        checks.append('30hz_causal_hold_uses_exact_source_frames_and_native_50hz_worker_without_dataset_changes')
        # Occupied-port startup must surface the worker exception, not leave
        # a silently dead sender or an ACK waiter blocked indefinitely.
        context = zmq.Context()
        occupied = context.socket(zmq.PUB)
        occupied.setsockopt(zmq.LINGER, 0)
        port = occupied.bind_to_random_port('tcp://127.0.0.1')
        failed = DatasetTokenSender(good, 3, args.sonic_root, port)
        try:
            try:
                failed.start()
            except RuntimeError:
                assert failed.snapshot()['exceptions'] and failed.snapshot()['state'] == 'failed'
            else:
                raise AssertionError('Occupied bind port accepted')
        finally:
            failed.close()
            occupied.close(linger=0)
            context.term()
        checks.append('startup_transport_failure_propagated_and_closed')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {'status': 'passed', 'checks': checks, 'checks_passed': len(checks),
              'sonic_executed': False, 'dataset_modified': False, 'loopback_sender_snapshot': snapshot,
              'loopback_30hz_sender_snapshot': snapshot30,
              'source_sha256': hashlib.sha256(Path(__file__).with_name('g1_dataset_token_sender.py').read_bytes()).hexdigest()}
    (args.output_dir / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'status': report['status'], 'checks_passed': len(checks),
                      'report': str(args.output_dir / 'validation.json')}))


if __name__ == '__main__':
    main()
