"""Exercise tracking rejection through the installed manager's real state machine."""
import ast
from enum import Enum, IntEnum
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from g1_pico_tracking_guard import TrackingInputError, install_tracking_guard, validate_body_poses


HERE = Path(__file__).parent
ROOT = Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl')


def recorded_neutral(run):
    path = HERE/'g1-humanoidbench-teleop'/run/'sessions/001/pose_alignment.jsonl'
    record = next(json.loads(line) for line in path.read_text().splitlines()
                  if json.loads(line)['event'] == 'alignment_calibration')
    raw = np.zeros((24, 7))
    raw[:, 6] = 1
    raw[record['trunk_joint_indices']] = record['sdk_trunk_poses']
    return raw


def recorded_h06_bending():
    """Keep the recorded 24-joint samples intact for the H06 regression."""
    path = (HERE/'g1-humanoidbench-teleop'/
            'reference_apartment_H06_20261110_171531_966aa0'/
            'sessions/002/pose_alignment.jsonl')
    records = [json.loads(line) for line in path.read_text().splitlines()]
    neutral = next(np.asarray(record['sdk_body_poses'], dtype=float)
                   for record in records if record['event'] == 'alignment_calibration')
    poses = [np.asarray(record['sdk_body_poses'], dtype=float)
             for record in records if record['event'] == 'pose_alignment']
    assert poses, 'H06 recording contains no pose frames'
    return neutral, poses


def bend_upper_body(raw, target_angle):
    """Continue the recorded bend around the lower spine, keeping pelvis fixed."""
    upper = np.array([6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23])
    pivot = raw[3, :3]
    trunk = raw[12, :3]-raw[0, :3]
    horizontal = trunk.copy()
    horizontal[1] = 0.
    horizontal /= np.linalg.norm(horizontal)
    axis = np.cross([0., 1., 0.], horizontal)

    def rotated(degrees):
        result = raw.copy()
        rotation = Rotation.from_rotvec(np.radians(degrees)*axis)
        result[upper, :3] = rotation.apply(raw[upper, :3]-pivot)+pivot
        result[upper, 3:] = (rotation*Rotation.from_quat(raw[upper, 3:])).as_quat()
        return result

    def angle(value):
        vector = value[12, :3]-value[0, :3]
        return np.degrees(np.arccos(np.clip(vector[1]/np.linalg.norm(vector), -1., 1.)))

    low, high = 0., 120.
    assert angle(raw) < target_angle < angle(rotated(high))
    for _ in range(60):
        middle = (low+high)/2.
        if angle(rotated(middle)) < target_angle:
            low = middle
        else:
            high = middle
    result = rotated((low+high)/2.)
    np.testing.assert_allclose(angle(result), target_angle, atol=1.e-10)
    np.testing.assert_array_equal(result[[0, 1, 2, 3]], raw[[0, 1, 2, 3]])
    return result


def state_machine(neutral, *, invalid_after_start=None, stale=False, replay_poses=None,
                  recovery_controls=None):
    source = ROOT/'gear_sonic/scripts/pico_manager_thread_server.py'
    nodes = [node for node in ast.parse(source.read_text()).body
             if getattr(node, 'name', '') in ('StreamMode', 'LocomotionMode', 'run_pico_manager')]
    events, flags = [], {}
    sample = dict(body_poses_np=neutral, timestamp_monotonic=-1 if stale else 0., timestamp_ns=1)
    replay_index, replay_started = [0], [False]
    assert replay_poses is None or (replay_poses and invalid_after_start is None)

    class Reader:
        def __init__(self, **kwargs):
            self.sample = sample
        def get_latest(self): return self.sample
        def start(self): pass
        def stop(self): flags['reader_stopped'] = True

    class ThreePoint:
        def __init__(self, **kwargs): pass
        def calibrate_now(self, poses):
            events.append('calibration')
            return True
        def close(self): flags['three_point_closed'] = True

    class Pose:
        def __init__(self, reader, socket, **kwargs):
            self.reader, self.socket = reader, socket
        def reset_yaw(self): pass
        def on_mode_exit(self): pass
        def run_once(self):
            self.socket.send({'kind': 'pose', 'raw': self.reader.get_latest()['body_poses_np']})
            if replay_poses is not None:
                replay_index[0] += 1
                if replay_index[0] < len(replay_poses):
                    sample['body_poses_np'] = replay_poses[replay_index[0]]

    class Planner:
        def __init__(self, **kwargs): pass
        def reset_yaw(self): pass
        def run_once(self, mode): events.append('planner')

    class Socket:
        def bind(self, address): pass
        def send(self, message):
            events.append(message)
            if message.get('kind') == 'command' and message['start'] and invalid_after_start is not None:
                sample['body_poses_np'] = invalid_after_start
            if (message.get('kind') == 'command' and message['start']
                    and replay_poses is not None and not replay_started[0]):
                sample['body_poses_np'] = replay_poses[0]
                replay_started[0] = True
        def close(self): flags['socket_closed'] = True

    class Context:
        def socket(self, kind): return Socket()
        def term(self): flags['context_closed'] = True

    poll = [0]
    # Four-key start, release, then A+X. Invalid four-key start must stay OFF.
    sequence = [(True,)*4, (False,)*4, (True, False, True, False), (False,)*4]
    if recovery_controls is not None:
        sequence += [(True,False,False,False), (False,)*4,
                     (False,True,False,False), *[(False,)*4]*4]
    def buttons():
        value = sequence[min(poll[0], len(sequence)-1)]
        poll[0] += 1
        return value

    def pack(data, topic='pose', version=3):
        if poll[0] >= len(sequence) and (replay_poses is None or replay_index[0] >= len(replay_poses)):
            raise KeyboardInterrupt()
        return dict(kind=topic, **data)

    namespace = dict(Enum=Enum, IntEnum=IntEnum, np=np, PicoReader=Reader, ThreePointPose=ThreePoint,
                     PoseStreamer=Pose, PlannerStreamer=Planner, get_abxy_buttons=buttons,
                     get_controller_inputs=lambda: (False, 0, 0, .8 if recovery_controls is not None and poll[0] in (5,7) else 0, 0),
                     get_axis_clicks=lambda: (False, recovery_controls is not None and poll[0] in (7,8,9)),
                     time=SimpleNamespace(sleep=lambda seconds: None),
                     xrt=SimpleNamespace(init=lambda: None, is_body_data_available=lambda: True),
                     subprocess=SimpleNamespace(Popen=lambda args: None),
                     zmq=SimpleNamespace(Context=Context, PUB=1), pack_pose_message=pack,
                     build_command_message=lambda **kwargs: dict(kind='command', **kwargs))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), namespace)
    manager = SimpleNamespace(**namespace)
    guard = install_tracking_guard(manager, clock=lambda: 0.)
    if recovery_controls is not None:
        from g1_pico_scene_reset import install_scene_reset
        install_scene_reset(manager, recovery_controls, clock=lambda: poll[0]*.5)
    # The extracted function's globals must use precisely the wrapped entry points.
    for key in ('get_abxy_buttons', 'build_command_message', 'get_axis_clicks'):
        namespace[key] = getattr(manager, key)
    error = None
    try:
        namespace['run_pico_manager']()
    except TrackingInputError as exc:
        error = str(exc)
    assert flags == dict(reader_stopped=True, three_point_closed=True, socket_closed=True, context_closed=True)
    return events, guard, error


def transient_sample_recovery(neutral):
    """A 264 ms SDK gap suppresses output; fresh data resumes unchanged."""
    now = [0.]
    sample = [dict(body_poses_np=neutral.copy(), timestamp_monotonic=0., timestamp_ns=1)]
    sent = []
    class Reader:
        def __init__(self): pass
        def get_latest(self): return sample[0]
    class Pose:
        def run_once(self): sent.append(self.reader.get_latest())
    class ThreePoint:
        def calibrate_now(self, poses): return True
    manager = SimpleNamespace(PicoReader=Reader, PoseStreamer=Pose,
        ThreePointPose=ThreePoint, get_abxy_buttons=lambda: (False,)*4,
        build_command_message=lambda **kw: kw)
    guard = install_tracking_guard(manager, clock=lambda: now[0])
    pose = Pose(); pose.reader = Reader(); original_reader = pose.reader
    guard.calibrated = True
    pose.run_once(); assert len(sent) == 1
    now[0] = .264
    pose.run_once(); assert len(sent) == 1 and guard.waiting_for_sample
    now[0] = 2.
    pose.run_once(); assert len(sent) == 1  # Never retransmit an old frame.
    sample[0] = None
    pose.run_once(); assert len(sent) == 1
    sample[0] = dict(body_poses_np=neutral.copy(), timestamp_monotonic=2., timestamp_ns=2)
    pose.run_once(); assert len(sent) == 2 and not guard.waiting_for_sample
    assert pose.reader is original_reader
    np.testing.assert_array_equal(sent[-1]['body_poses_np'], neutral)
    sample[0]['body_poses_np'][:] = 0
    pose.run_once()
    assert len(sent) == 2 and guard.waiting_for_sample, 'Invalid geometry was streamed'
    sample[0] = dict(body_poses_np=neutral.copy(), timestamp_monotonic=3., timestamp_ns=3)
    pose.run_once()
    assert len(sent) == 2 and guard.waiting_for_sample, 'Future timestamp was streamed'
    sample[0]['timestamp_monotonic'] = 2.
    pose.run_once()
    assert len(sent) == 3 and not guard.waiting_for_sample
    np.testing.assert_array_equal(sent[-1]['body_poses_np'], neutral)


def main():
    good = recorded_neutral('reference_apartment_H06_20261030_211229_5a70e2')
    bad = recorded_neutral('reference_apartment_H06_20261030_220150_f3d27c')
    transient_sample_recovery(good)
    original = good.copy()
    upright = validate_body_poses(good, calibration=True)
    try:
        validate_body_poses(bad, calibration=True)
        raise AssertionError('horizontal recording accepted')
    except TrackingInputError as exc:
        recorded_rejection = str(exc)
    for value in (good*np.nan, np.zeros((24, 7))):
        try:
            validate_body_poses(value)
            raise AssertionError('invalid input accepted')
        except TrackingInputError:
            pass
    for pitch in (45, 60):
        value = good.copy()
        rotation = Rotation.from_euler('x', pitch, degrees=True)
        value[:, :3] = rotation.apply(good[:, :3]-good[0, :3])+good[0, :3]
        value[:, 3:] = (rotation*Rotation.from_quat(good[:, 3:])).as_quat()
        validate_body_poses(value)
    inverted = good.copy()
    inverted[:, :3] *= -1
    try:
        validate_body_poses(inverted)
        raise AssertionError('inverted body accepted')
    except TrackingInputError:
        pass
    events, guard, error = state_machine(bad)
    assert not any(isinstance(event, dict) and event.get('kind') in ('command', 'pose') for event in events)
    assert not guard.calibrated and error is None
    events, guard, error = state_machine(good, stale=True)
    assert not any(isinstance(event, dict) and event.get('kind') == 'command' for event in events)
    events, guard, error = state_machine(good)
    assert any(isinstance(event, dict) and event.get('kind') == 'pose' for event in events)
    assert guard.calibrated and error is None
    events, guard, error = state_machine(good, invalid_after_start=inverted)
    assert any(isinstance(event, dict) and event.get('kind') == 'command' for event in events)
    assert not any(isinstance(event, dict) and event.get('kind') == 'pose' for event in events)
    assert error is None and guard.waiting_for_sample
    assert any(isinstance(e,dict) and e.get('kind') == 'manager_state' for e in events)
    with tempfile.TemporaryDirectory() as folder:
        request = Path(folder)/'scene_reset_request.json'
        events, guard, error = state_machine(good, invalid_after_start=inverted,
                                             recovery_controls=request)
        states = [e for e in events if isinstance(e,dict) and e.get('kind') == 'manager_state']
        assert error is None and guard.waiting_for_sample
        assert any(bool(e['toggle_data_collection'][0]) for e in states), 'Save edge lost after invalid pose'
        assert any(bool(e['toggle_data_abort'][0]) for e in states), 'Discard edge lost after invalid pose'
        assert json.loads(request.read_text())['trigger'] == 'pico_right_stick_hold'
        assert not any(isinstance(e,dict) and e.get('kind') == 'pose' for e in events)
    h06_neutral, recorded_poses = recorded_h06_bending()
    validate_body_poses(h06_neutral, calibration=True)
    recorded_originals = [value.copy() for value in recorded_poses]
    for value in recorded_poses:
        validate_body_poses(value)
    events, guard, error = state_machine(h06_neutral, replay_poses=recorded_poses)
    sent_poses = [event['raw'] for event in events
                  if isinstance(event, dict) and event.get('kind') == 'pose']
    assert error is None and guard.calibrated and len(sent_poses) == len(recorded_poses)
    for sent, recorded in zip(sent_poses, recorded_poses):
        np.testing.assert_array_equal(sent, recorded)
    deep_bend_angles = (75.2, 80., 90.)
    for target_angle in deep_bend_angles:
        value = bend_upper_body(recorded_poses[-1], target_angle)
        validate_body_poses(value)
        try:
            validate_body_poses(value, calibration=True)
            raise AssertionError('deep bend accepted for upright calibration')
        except TrackingInputError:
            pass
        events, guard, error = state_machine(h06_neutral, invalid_after_start=value)
        sent_poses = [event['raw'] for event in events
                      if isinstance(event, dict) and event.get('kind') == 'pose']
        assert error is None and guard.calibrated and sent_poses
        for sent in sent_poses:
            np.testing.assert_array_equal(sent, value)
    # A whole-body tip still fails the pelvis checks even though a waist bend
    # no longer fails merely because the neck-to-root line approaches horizontal.
    tipped = h06_neutral.copy()
    rotation = Rotation.from_euler('x', 90., degrees=True)
    tipped[:, :3] = rotation.apply(tipped[:, :3]-tipped[0, :3])+tipped[0, :3]
    tipped[:, 3:] = (rotation*Rotation.from_quat(tipped[:, 3:])).as_quat()
    try:
        validate_body_poses(tipped)
        raise AssertionError('whole-body horizontal input accepted')
    except TrackingInputError:
        pass
    for value, original_value in zip(recorded_poses, recorded_originals):
        np.testing.assert_array_equal(value, original_value)
    np.testing.assert_array_equal(good, original)
    report = dict(status='passed', transient_stale_frame_dropped_and_fresh_frame_resumes=True, recorded_normal_calibration=upright,
                  recorded_invalid_calibration_rejection=recorded_rejection,
                  actual_manager_state_machine_exercised=True,
                  invalid_start_and_stale_sample_start_blocked=True,
                  valid_start_and_stationary_pose_preserved=True,
                  invalid_pose_dropped_without_exiting_manager=True,
                  save_discard_and_right_stick_reset_survive_invalid_pose=True,
                  h06_recorded_pose_frames_replayed_unchanged=len(recorded_poses),
                  h06_deep_bend_angles_deg=list(deep_bend_angles),
                  deep_bending_allowed_only_after_upright_calibration=True,
                  deep_bend_manager_streams_exact_sample=True,
                  whole_body_horizontal_still_rejected=True,
                  live_pico_dds_sonic_tested=False)
    (HERE/'g1-pico-tracking-guard-validation.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
