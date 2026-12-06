"""Read-only, heading-independent torso alignment diagnostics."""
import time

import numpy as np
from scipy.spatial.transform import Rotation


TRUNK = (0, 1, 2, 3, 6, 9, 12, 16, 17)


def joint_lean(joints, frame):
    points = np.asarray(joints, dtype=float)
    if points.ndim != 2 or points.shape[0] < 18 or points.shape[1] != 3 or not np.isfinite(points).all():
        return None
    if frame == 'unity':
        up = np.array([0., 1., 0.])
    elif frame == 'robot':
        up = np.array([0., 0., 1.])
    else:
        raise ValueError(frame)
    left = points[1]-points[2]
    left -= up*(left@up)
    if np.linalg.norm(left) < .03:
        left = points[16]-points[17]
        left -= up*(left@up)
    if np.linalg.norm(left) < .03:
        return None
    left /= np.linalg.norm(left)
    # SDK joint rotations follow SMPL anatomy. The neutral SDK root has its
    # anatomical front along -Z after the manager's Ry(180) bone-basis offset;
    # Unity's camera +Z convention is not this skeleton's anatomical front.
    # The proper Y-up -> Z-up rotation preserves cross-product orientation.
    forward = np.cross(left, up)
    trunk = points[12]-points[0]
    height = float(trunk@up)
    if height < .1:
        return None
    return {'forward_deg': float(np.degrees(np.arctan2(trunk@forward, height))),
            'left_deg': float(np.degrees(np.arctan2(trunk@left, height)))}


def reference_lean(pose):
    if 'smpl_joints' not in pose or 'body_quat_w' not in pose:
        return None
    joints = np.asarray(pose['smpl_joints'], dtype=float).reshape(-1, 24, 3)[-1]
    quat = np.asarray(pose['body_quat_w'], dtype=float).reshape(-1, 4)[-1]
    if not np.isfinite(quat).all() or np.linalg.norm(quat) < 1e-8:
        return None
    world = Rotation.from_quat(quat[[1, 2, 3, 0]]).apply(joints)
    return joint_lean(world, 'robot')


def robot_posture(adapter):
    d = adapter.data
    pelvis = d.xmat[adapter.pelvis].reshape(3, 3)
    torso = d.xmat[adapter.torso].reshape(3, 3)
    forward = pelvis[:, 0].copy()
    forward[2] = 0.
    forward /= max(np.linalg.norm(forward), 1e-8)
    result = {'torso_forward_deg': float(np.degrees(np.arctan2(torso[:, 2]@forward, torso[2, 2]))),
              'pelvis_forward_deg': float(np.degrees(np.arctan2(pelvis[:, 2]@forward, pelvis[2, 2]))),
              'waist_pitch_actual_deg': float(np.degrees(d.qpos[adapter.qa[14]])),
              'waist_pitch_target_deg': None}
    prefix = adapter.model.body(adapter.pelvis).name.removesuffix('pelvis')
    feet = np.array([d.xpos[adapter.model.body(prefix+side+'_ankle_roll_link').id]
                     for side in ('left', 'right')])
    result.update(pelvis_position_m=d.xpos[adapter.pelvis].tolist(),
                  center_of_mass_m=d.subtree_com[adapter.pelvis].tolist(),
                  ankle_positions_m=feet.tolist(),
                  com_forward_relative_to_ankles_m=float((d.subtree_com[adapter.pelvis]-feet.mean(axis=0))@forward))
    if adapter.last_command is not None:
        result['waist_pitch_target_deg'] = float(np.degrees(adapter.last_command[14*5]))
    return result


def install_alignment_log(manager, path, *, clock=time.monotonic):
    """Observe SDK samples, calibration and outgoing poses without altering them."""
    from g1_pose_trace import TraceWriter
    writer = TraceWriter(path)
    writer.emit('alignment_convention', version=2,
                anatomical_forward='cross(left_hip_minus_right_hip, up)',
                legacy_unity_forward_sign_corrected=True,
                sdk_payload='full_24_joint_position_xyzw_quaternion')
    original_compute = manager.compute_from_body_poses
    original_pack = manager.pack_pose_message
    original_calibrate = manager.ThreePointPose.calibrate_now
    state = {'raw': None, 'neutral': None, 'last': -float('inf')}

    def valid_raw(value):
        raw = np.asarray(value)
        return raw.copy() if raw.ndim == 2 and raw.shape[0] >= 18 and raw.shape[1] == 7 and np.isfinite(raw).all() else None

    def compute(parents, device, body_poses_np):
        result = original_compute(parents, device, body_poses_np)
        state['raw'] = valid_raw(body_poses_np)
        return result

    def calibrate(instance, body_poses_np):
        result = original_calibrate(instance, body_poses_np)
        raw = valid_raw(body_poses_np)
        state['neutral'] = joint_lean(raw[:, :3], 'unity') if result and raw is not None else None
        writer.emit('alignment_calibration', success=bool(result), sdk_lean=state['neutral'],
                    convention_version=2,
                    sdk_body_poses=raw.tolist() if raw is not None else None,
                    trunk_joint_indices=TRUNK, sdk_trunk_poses=raw[list(TRUNK)].tolist() if raw is not None else None)
        return result

    def pack(pose, topic='pose', version=3):
        payload = original_pack(pose, topic=topic, version=version)
        now = clock()
        if topic == 'pose' and 'smpl_joints' in pose and now-state['last'] >= .1:
            state['last'] = now
            try:
                raw = state['raw']
                if not all(np.isfinite(np.asarray(pose[name], dtype=float)).all()
                           for name in ('smpl_joints', 'body_quat_w')):
                    raise ValueError('Nonfinite reference pose')
                human = joint_lean(raw[:, :3], 'unity') if raw is not None else None
                neutral = state['neutral']
                writer.emit('pose_alignment', sdk_lean=human, reference_lean=reference_lean(pose),
                            convention_version=2,
                            sdk_body_poses=raw.tolist() if raw is not None else None,
                            pitch_mode=getattr(getattr(manager, 'pose_pitch_alignment', None), 'mode', 'upstream'),
                            sdk_forward_delta_deg=(human['forward_deg']-neutral['forward_deg']
                                                   if human is not None and neutral is not None else None),
                            trunk_joint_indices=TRUNK,
                            sdk_trunk_poses=raw[list(TRUNK)].tolist() if raw is not None else None,
                            reference_body_quat_w=np.asarray(pose['body_quat_w']).reshape(-1, 4)[-1].tolist(),
                            reference_body_joints=np.asarray(pose['smpl_joints']).reshape(-1, 24, 3)[-1].tolist(),
                            reference_smpl_pose=np.asarray(pose['smpl_pose']).reshape(-1, 63)[-1].tolist()
                                                if 'smpl_pose' in pose else None,
                            reference_trunk_joints=np.asarray(pose['smpl_joints']).reshape(-1, 24, 3)[-1, list(TRUNK)].tolist(),
                            frame_index=int(np.asarray(pose['frame_index']).reshape(-1)[-1]))
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                writer.emit('alignment_sample_invalid', reason=str(exc))
        return payload

    manager.compute_from_body_poses = compute
    manager.ThreePointPose.calibrate_now = calibrate
    manager.pack_pose_message = pack
    return writer
