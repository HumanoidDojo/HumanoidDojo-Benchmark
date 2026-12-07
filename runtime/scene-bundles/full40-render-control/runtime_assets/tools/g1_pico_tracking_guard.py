"""Reject invalid PICO body tracking before calibration and full-body streaming.

The SDK's receipt timestamp can establish sample age. An unchanged pose alone
cannot establish tracking loss, so a stationary person is never rejected for
having identical joint values across samples.
"""
import time
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation


class TrackingInputError(RuntimeError):
    """Invalid tracking input; active pose rejection must preserve buttons."""


class TrackingSampleUnavailable(TrackingInputError):
    """No fresh sample yet; suppress output without killing the input reader."""


def validate_body_poses(poses, *, calibration=False):
    """Validate Unity Y-up SDK joints without modifying their values.

    Calibration requires the neck and pelvis to be within 30 degrees of upright.
    During active tracking, the neck-to-pelvis line may become horizontal when
    reaching down. It is not a tracking-validity signal: keep the pelvis/spine,
    geometry and sample checks without applying the calibration chest constraint.
    """
    raw = np.asarray(poses, dtype=float)
    if raw.shape != (24, 7) or not np.isfinite(raw).all():
        raise TrackingInputError('body pose must contain 24 finite position/quaternion rows')
    norms = np.linalg.norm(raw[:, 3:], axis=1)
    if np.any((norms < .9) | (norms > 1.1)):
        raise TrackingInputError('body pose contains a non-unit or zero quaternion')
    points = raw[:, :3]
    hip_width = np.linalg.norm(points[1]-points[2])
    shoulder_width = np.linalg.norm(points[16]-points[17])
    if not .03 <= hip_width <= .8 or not .03 <= shoulder_width <= 1.0:
        raise TrackingInputError('body hip/shoulder geometry is degenerate')
    trunk = points[12]-points[0]
    pelvis_spine = points[3]-points[0]
    trunk_length, spine_length = np.linalg.norm(trunk), np.linalg.norm(pelvis_spine)
    if not .15 <= trunk_length <= 1.0 or not .03 <= spine_length <= .4:
        raise TrackingInputError('body trunk/spine geometry is degenerate')
    trunk_cos = float(trunk[1]/trunk_length)
    root_up = float(Rotation.from_quat(raw[0, 3:]).as_matrix()[1, 1])
    limit = float(np.cos(np.radians(30 if calibration else 75)))
    if calibration and trunk_cos < limit:
        raise TrackingInputError(f'chest is not upright enough ({np.degrees(np.arccos(np.clip(trunk_cos, -1, 1))):.1f} deg from up)')
    if root_up < limit or pelvis_spine[1]/spine_length < (limit if calibration else .1):
        raise TrackingInputError('pelvis is horizontal, inverted or unsuitable for upright calibration')
    return {'trunk_angle_from_up_deg': float(np.degrees(np.arccos(np.clip(trunk_cos, -1, 1)))),
            'pelvis_angle_from_up_deg': float(np.degrees(np.arccos(np.clip(root_up, -1, 1))))}


class TrackingGuard:
    def __init__(self, *, max_sample_age_s=.25, clock=time.monotonic):
        self.max_sample_age_s = max_sample_age_s
        self.clock = clock
        self.reader = None
        self.calibrated = False
        self.policy_started = False
        self.blocked_combo = False
        self.last_warning = -float('inf')
        self.last_reason = None
        self.waiting_for_sample = False
        self.last_wait_warning = -float('inf')

    def validate_sample(self, sample, *, calibration=False):
        if sample is None:
            raise TrackingSampleUnavailable('no body tracking sample')
        stamp = sample.get('timestamp_monotonic')
        if stamp is None or not np.isfinite(stamp):
            raise TrackingInputError('body tracking receipt timestamp is missing')
        age = self.clock()-float(stamp)
        if age < -.05:
            raise TrackingInputError('body tracking receipt timestamp is in the future')
        if age > self.max_sample_age_s:
            raise TrackingSampleUnavailable(f'body tracking sample is stale ({age*1000:.0f} ms)')
        if not isinstance(sample.get('timestamp_ns'), (int, np.integer)) or sample['timestamp_ns'] <= 0:
            raise TrackingInputError('body tracking device timestamp is invalid')
        validate_body_poses(sample.get('body_poses_np'), calibration=calibration)
        return sample

    def warn(self, reason):
        now = self.clock()
        if reason != self.last_reason or now-self.last_warning >= 2:
            print('[PICO tracking] 已阻止启动：'+reason+'。请站直并恢复身体追踪，'
                  '松开后重新按 A+B+X+Y 标定。', flush=True)
            self.last_reason, self.last_warning = reason, now


def install_tracking_guard(manager, *, max_sample_age_s=.25, clock=time.monotonic):
    """Wrap the installed manager while preserving valid messages and controls.

    The real manager ignores calibrate_now's boolean return, so start is also
    gated at the button edge and command construction. PoseStreamer.run_once is
    called synchronously by run_pico_manager. Missing/old frames emit no pose;
    SonicProcess's existing tracking timeout handles sustained input loss.
    Invalid geometry/timestamps also emit no pose. Keep the manager loop alive
    so save/discard and reset buttons remain available after a physical failure.
    Calibration/start still require valid upright tracking.
    """
    guard = TrackingGuard(max_sample_age_s=max_sample_age_s, clock=clock)
    manager.body_tracking_guard = guard
    reader_init = manager.PicoReader.__init__
    buttons = manager.get_abxy_buttons
    calibrate = manager.ThreePointPose.calibrate_now
    run_pose = manager.PoseStreamer.run_once
    command = manager.build_command_message

    def init_reader(instance, *args, **kwargs):
        reader_init(instance, *args, **kwargs)
        guard.reader = instance

    def guarded_buttons():
        values = buttons()
        combo = all(values)
        if not combo:
            guard.blocked_combo = False
        if combo and not guard.policy_started:
            try:
                guard.validate_sample(guard.reader.get_latest() if guard.reader is not None else None,
                                      calibration=True)
            except TrackingInputError as exc:
                guard.blocked_combo = True
                guard.warn(str(exc))
            if guard.blocked_combo:
                return False, False, False, False
        return values

    def guarded_calibrate(instance, poses):
        guard.calibrated = False
        # Check both the exact argument and SDK sample age at the calibration edge.
        guard.validate_sample(guard.reader.get_latest() if guard.reader is not None else None,
                              calibration=True)
        validate_body_poses(poses, calibration=True)
        result = calibrate(instance, poses)
        guard.calibrated = bool(result)
        return result

    def guarded_command(start, stop, planner, delta_heading=None):
        if start and not stop and not guard.calibrated:
            raise TrackingInputError('policy start refused: valid upright calibration is required')
        # Preserve the original signature, payload, stop behavior and exceptions.
        result = command(start=start, stop=stop, planner=planner, delta_heading=delta_heading)
        if stop:
            guard.policy_started = False
        elif start:
            guard.policy_started = True
        return result

    def guarded_pose(instance):
        if not guard.calibrated:
            raise TrackingInputError('full-body streaming refused: upright calibration is required')
        try:
            sample = guard.validate_sample(instance.reader.get_latest())
        except TrackingInputError as exc:
            now = guard.clock()
            if not guard.waiting_for_sample or now-guard.last_wait_warning >= 2:
                print('[PICO tracking] 暂不发送无效/过期/缺失姿态帧：'+str(exc)+
                      '；保存、丢弃和重置按键继续接收，持续断流由遥操作超时保护处理。', flush=True)
                guard.last_wait_warning = now
            guard.waiting_for_sample = True
            return None
        if guard.waiting_for_sample:
            print('[PICO tracking] 新鲜有效姿态已恢复，继续发送。', flush=True)
            guard.waiting_for_sample = False
        # Stream exactly the validated sample, even if the SDK reader advances
        # between validation and the original run_once's get_latest call.
        reader = instance.reader
        instance.reader = SimpleNamespace(get_latest=lambda: sample)
        try:
            return run_pose(instance)
        finally:
            instance.reader = reader

    manager.PicoReader.__init__ = init_reader
    manager.get_abxy_buttons = guarded_buttons
    manager.ThreePointPose.calibrate_now = guarded_calibrate
    manager.build_command_message = guarded_command
    manager.PoseStreamer.run_once = guarded_pose
    return guard
