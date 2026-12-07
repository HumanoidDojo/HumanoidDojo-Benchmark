"""Verify alignment signs and that diagnostics preserve control messages."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from g1_pose_alignment import joint_lean, reference_lean, robot_posture, install_alignment_log


def skeleton(pitch, side=0):
    points = np.tile([0., 0., .8], (24, 1))
    points[1] += [0, .1, 0]
    points[2] += [0, -.1, 0]
    points[12] += [.5*np.tan(np.radians(pitch)), .5*np.tan(np.radians(side)), .5]
    points[16], points[17] = points[12]+[0, .2, 0], points[12]-[0, .2, 0]
    return points


def sdk_from_robot(points):
    # A proper rotation: SDK anatomy has left=-X, up=Y, front=-Z.
    # The old fixture reflected front to +Z and encoded the diagnostic bug.
    return points[:, [1, 2, 0]]*[-1, 1, -1]


def check_smpl_anatomical_contract(root):
    """Use the actual SMPL feet as an independent front-direction reference."""
    import torch
    from gear_sonic.trl.utils.torch_transform import compute_human_joints
    cwd = Path.cwd()
    try:
        os.chdir(root)  # The installed SMPL helper resolves its asset relative to root.
        rest = compute_human_joints(body_pose=torch.zeros((1, 63)),
                                    global_orient=torch.zeros((1, 3))).detach().cpu().numpy()[0]
    finally:
        os.chdir(cwd)
    # Original manager's fixed bone-basis offset, not a new retargeting rule.
    sdk = Rotation.from_euler('y', 180, degrees=True).apply(rest)
    up = np.array([0., 1., 0.])
    left = sdk[1]-sdk[2]
    left[1] = 0
    left /= np.linalg.norm(left)
    forward = np.cross(left, up)
    toes = np.mean([sdk[10]-sdk[7], sdk[11]-sdk[8]], axis=0)
    assert left[0] < -.99 and forward[2] < -.99
    assert toes@forward > .1, (toes, forward)
    assert toes@np.cross(up, left) < -.1
    y_to_z = Rotation.from_euler('x', 90, degrees=True)
    world = y_to_z.apply(sdk)
    for key in ('forward_deg', 'left_deg'):
        np.testing.assert_allclose(joint_lean(sdk, 'unity')[key],
                                   joint_lean(world, 'robot')[key], atol=1e-9)
    return {'smpl_left_hip_minus_right_hip': (rest[1]-rest[2]).tolist(),
            'smpl_ankle_to_foot_mean': np.mean([rest[10]-rest[7], rest[11]-rest[8]], axis=0).tolist(),
            'sdk_anatomical_front': forward.tolist(),
            'sdk_toe_projection_on_front_m': float(toes@forward)}


def main():
    root = Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl')
    sys.path.insert(0, str(root))
    from gear_sonic.utils.teleop.zmq.zmq_planner_sender import pack_pose_message
    checks = {}
    for pitch in (-20, 0, 20):
        for yaw in (-150, 0, 90):
            joints = Rotation.from_euler('z', yaw, degrees=True).apply(skeleton(pitch, 8))
            unity = sdk_from_robot(joints)
            for points, frame in ((joints, 'robot'), (unity, 'unity')):
                result = joint_lean(points, frame)
                np.testing.assert_allclose([result['forward_deg'], result['left_deg']], [pitch, 8], atol=1e-12)
    assert joint_lean(np.zeros((24, 3)), 'unity') is None
    checks['forward_side_and_heading_signs'] = True
    contract = check_smpl_anatomical_contract(root)
    checks['actual_smpl_toes_confirm_sdk_negative_z_front_and_proper_rotation'] = True
    local = skeleton(15)
    rotation = Rotation.from_euler('z', 123, degrees=True)
    quat = rotation.as_quat()[[3, 0, 1, 2]]
    reference = {'smpl_joints': np.repeat(local[None], 5, axis=0).astype('f4'),
                 'body_quat_w': np.repeat(quat[None], 5, axis=0).astype('f4'),
                 'smpl_pose': np.arange(5*21*3, dtype='f4').reshape(5, 21, 3)/1000,
                 'frame_index': np.arange(5, dtype='int64')}
    np.testing.assert_allclose(reference_lean(reference)['forward_deg'], 15, atol=1e-5)
    checks['reference_reconstructed_from_body_quaternion'] = True

    class ThreePoint:
        def calibrate_now(self, raw):
            return True

    opaque_result = object()
    manager = SimpleNamespace(ThreePointPose=ThreePoint, pack_pose_message=pack_pose_message,
                              compute_from_body_poses=lambda *args: opaque_result)
    neutral = np.zeros((24, 7))
    neutral[:, :3] = sdk_from_robot(skeleton(0))
    neutral[:, 6] = 1
    human = neutral.copy()
    human[:, :3] = sdk_from_robot(skeleton(15))
    reverse = copy.deepcopy(reference)
    reverse['smpl_joints'][:] = skeleton(-15)
    before_human, before_reference = human.copy(), copy.deepcopy(reverse)
    tick = [0.]
    with tempfile.TemporaryDirectory(prefix='g1-pose-alignment-') as directory:
        path = Path(directory)/'alignment.jsonl'
        trace = install_alignment_log(manager, path, clock=lambda: tick[0])
        try:
            assert manager.ThreePointPose().calibrate_now(neutral) is True
            assert manager.compute_from_body_poses([], 'cpu', human) is opaque_result
            for version in (3, 4):
                expected = pack_pose_message(reverse, version=version)
                assert manager.pack_pose_message(reverse, version=version) == expected
                tick[0] += .2
            command = {'stream_mode': np.array([1], dtype='int32')}
            assert manager.pack_pose_message(command, topic='manager_state') == pack_pose_message(command, topic='manager_state')
            np.testing.assert_array_equal(human, before_human)
            for name in reverse:
                np.testing.assert_array_equal(reverse[name], before_reference[name])
        finally:
            trace.close()
        events = [json.loads(line) for line in path.read_text().splitlines()]
        samples = [event for event in events if event['event'] == 'pose_alignment']
        convention = next(event for event in events if event['event'] == 'alignment_convention')
        assert convention['version'] == 2
        assert convention['anatomical_forward'] == 'cross(left_hip_minus_right_hip, up)'
        calibration = next(event for event in events if event['event'] == 'alignment_calibration')
        assert calibration['convention_version'] == 2
        np.testing.assert_array_equal(calibration['sdk_body_poses'], neutral)
        assert len(samples) == 2
        for sample in samples:
            assert sample['convention_version'] == 2
            np.testing.assert_array_equal(sample['sdk_body_poses'], human)
            np.testing.assert_array_equal(sample['reference_body_joints'], reverse['smpl_joints'][-1])
            np.testing.assert_array_equal(sample['reference_smpl_pose'], reverse['smpl_pose'][-1].reshape(63))
        np.testing.assert_allclose(samples[0]['sdk_forward_delta_deg'], 15, atol=1e-9)
        np.testing.assert_allclose(samples[0]['reference_lean']['forward_deg'], -15, atol=1e-5)
        assert trace.error is None
    checks['real_wire_bytes_unchanged_v3_v4'] = True
    checks['raw_input_and_reference_arrays_unchanged'] = True
    checks['opposite_human_reference_signs_are_detectable'] = True
    checks['convention_version_and_full_24_joint_reference_logging'] = True

    model = mujoco.MjModel.from_xml_path(str(root/'gear_sonic_deploy/g1/g1_29dof_with_hand.xml'))
    data = mujoco.MjData(model)
    joint = model.joint('waist_pitch_joint').id
    qa = np.zeros(43, dtype=int)
    qa[14] = model.jnt_qposadr[joint]
    adapter = SimpleNamespace(model=model, data=data, qa=qa, pelvis=model.body('pelvis').id,
                              torso=model.body('torso_link').id, last_command=np.zeros(225))
    for pitch in (-10, 0, 10):
        data.qpos[qa[14]] = np.radians(pitch)
        adapter.last_command[14*5] = np.radians(pitch)
        mujoco.mj_forward(model, data)
        before = data.qpos.copy()
        posture = robot_posture(adapter)
        np.testing.assert_allclose([posture['torso_forward_deg'], posture['waist_pitch_actual_deg'],
                                    posture['waist_pitch_target_deg']], [pitch]*3, atol=1e-9)
        np.testing.assert_array_equal(data.qpos, before)
    checks['real_mujoco_posture_and_waist_signs'] = True
    output = Path(__file__).parent/'g1-pose-alignment-validation.json'
    report = {'status': 'passed', 'checks': checks, 'anatomical_contract': contract,
              'live_pico_tested': False,
              'human_reported_reverse_lean_fixed': False}
    output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
