"""Test PICO conversion against real SMPL toe geometry and articulated squats.

Recorded logs retain only nine trunk/hip/shoulder bones. Their replay tests
upper-body direction; a separate complete 24-joint fixture covers the legs.
No live PICO, DDS, policy balance or rendering is exercised.
"""
import argparse
import ast
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from g1_pico_pitch import TrunkPitchAlignment
from g1_pose_alignment import TRUNK, joint_lean

HERE = Path(__file__).resolve().parent
PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 22]


def load_converter(root):
    sys.path.insert(0, str(root))
    os.chdir(root)
    import torch
    from gear_sonic.trl.utils import torch_transform as transforms
    from gear_sonic.isaac_utils.rotations import remove_smpl_base_rot, smpl_root_ytoz_up
    path = root/'gear_sonic/scripts/pico_manager_thread_server.py'
    nodes = [node for node in ast.parse(path.read_text()).body
             if getattr(node, 'name', None) in ('process_smpl_joints', 'compute_from_body_poses')]
    namespace = dict(torch=torch, np=np, sRot=Rotation,
                     remove_smpl_base_rot=remove_smpl_base_rot, smpl_root_ytoz_up=smpl_root_ytoz_up)
    for name in ('angle_axis_to_quaternion', 'compute_human_joints', 'quat_apply', 'quat_inv',
                 'quaternion_to_angle_axis', 'quaternion_to_rotation_matrix'):
        namespace[name] = getattr(transforms, name)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['compute_from_body_poses']


def anatomical_basis(points, up):
    left = points[1]-points[2]
    left -= up*(left@up)
    left /= np.linalg.norm(left)
    return left, np.cross(left, up)


def lean(points, up):
    _, forward = anatomical_basis(points, up)
    trunk = points[12]-points[0]
    return float(np.degrees(np.arctan2(trunk@forward, trunk@up)))


def recorded_poses(record):
    value = np.zeros((24, 7))
    value[:, 6] = 1
    value[list(TRUNK)] = record['sdk_trunk_poses']
    return value


def world_joints(result):
    quat = result['global_orient_quat'].numpy()[0]
    return Rotation.from_quat(quat[[1, 2, 3, 0]]).apply(result['smpl_joints_local'].numpy()[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sonic-root', type=Path,
                        default=Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl'))
    parser.add_argument('--output', type=Path, default=HERE/'g1-pico-pitch-replay-validation.json')
    args = parser.parse_args()
    args.output = args.output.resolve()
    compute = load_converter(args.sonic_root.resolve())
    y_up, z_up = np.array([0., 1., 0.]), np.array([0., 0., 1.])
    neutral = np.zeros((24, 7))
    neutral[:, 6] = 1
    neutral_result = compute(PARENTS, 'cpu', neutral)
    sdk_rest = Rotation.from_euler('x', -90, degrees=True).apply(neutral_result['joints'].numpy()[0])
    neutral[:, :3] = sdk_rest
    left, forward = anatomical_basis(sdk_rest, y_up)
    toes = (sdk_rest[10]+sdk_rest[11]-sdk_rest[7]-sdk_rest[8])/2
    toe_forward_cos = float(toes@forward/np.linalg.norm(toes))
    # Toes establish anatomical forward without the torso diagnostic's sign.
    assert toe_forward_cos > .85, (toes, forward)
    assert toes@np.cross(y_up, left) < 0
    rows = []
    recordings = [('211229_small_lean', 'reference_apartment_H06_20261030_211229_5a70e2', '001'),
                  ('222106_squat', 'reference_apartment_H06_20261030_222106_7015b1', '002')]
    for label, run, session in recordings:
        path = HERE/'g1-humanoidbench-teleop'/run/'sessions'/session/'pose_alignment.jsonl'
        records = [json.loads(line) for line in path.read_text().splitlines()]
        calibration = next(record for record in records if record['event'] == 'alignment_calibration')
        candidate = TrunkPitchAlignment('upstream')
        candidate.calibrate(recorded_poses(calibration))
        human, sent = [], []
        for record in records:
            if record['event'] != 'pose_alignment':
                continue
            raw = recorded_poses(record)
            forwarded = candidate.apply(raw, PARENTS)
            np.testing.assert_array_equal(forwarded, raw)
            result = compute(PARENTS, 'cpu', forwarded)
            human.append(lean(raw[:, :3], y_up))
            sent.append(lean(world_joints(result), z_up))
            np.testing.assert_allclose(joint_lean(raw[:, :3], 'unity')['forward_deg'], human[-1])
        correlation = float(np.corrcoef(human, sent)[0, 1])
        rmse = float(np.sqrt(np.mean((np.asarray(human)-sent)**2)))
        assert correlation > .98 and rmse < 5, (label, correlation, rmse)
        if label.endswith('squat'):
            assert max(human) > 40 and max(sent) > 40
        rows.append({'recording': label, 'frames': len(human),
                     'sdk_anatomical_forward_range_deg': [min(human), max(human)],
                     'reference_forward_range_deg': [min(sent), max(sent)],
                     'forward_correlation': correlation, 'forward_rmse_deg': rmse,
                     'recorded_legs_available': False})

    # Actual SMPL rest offsets define a complete articulated 24-joint squat:
    # torso forward, thigh/shin compensation, feet forward, reaching arms.
    alignments = [TrunkPitchAlignment(mode) for mode in ('upstream', 'calibrated')]
    for alignment in alignments:
        alignment.calibrate(neutral)
        assert alignment.mode == 'upstream', 'Deprecated alias must preserve upstream conversion'
    deepest = None
    for amount in np.linspace(0, 1, 13):
        local = [Rotation.identity() for _ in range(24)]
        local[0] = Rotation.from_rotvec(left*np.radians(10*amount))
        for ids, angle in [((1, 2), -35), ((4, 5), 70), ((7, 8), -45),
                           ((16, 17), -30), ((18, 19), 50)]:
            for index in ids:
                local[index] = Rotation.from_rotvec(left*np.radians(angle*amount))
        rotations, positions = [], []
        for index, parent in enumerate(PARENTS):
            rotations.append(local[index] if parent < 0 else rotations[parent]*local[index])
            positions.append(sdk_rest[0] if parent < 0 else
                             positions[parent]+rotations[parent].apply(sdk_rest[index]-sdk_rest[parent]))
        raw = np.column_stack([positions, [rotation.as_quat() for rotation in rotations]])
        expected = compute(PARENTS, 'cpu', raw)
        for alignment in alignments:
            forwarded = alignment.apply(raw, PARENTS)
            np.testing.assert_array_equal(forwarded, raw)
            actual = compute(PARENTS, 'cpu', forwarded)
            for field in ('smpl_pose', 'joints', 'smpl_joints_local', 'global_orient_quat'):
                np.testing.assert_array_equal(actual[field].numpy(), expected[field].numpy())
        deepest = world_joints(expected)
    _, reference_forward = anatomical_basis(deepest, z_up)
    thigh_forward = [float((deepest[knee]-deepest[hip])@reference_forward)
                     for hip, knee in ((1, 4), (2, 5))]
    assert min(thigh_forward) > .1, thigh_forward
    assert lean(deepest, z_up) > 0
    # The fixture's pelvis/hip/knee/ankle rotations sum to zero at each ankle.
    # Squatting must therefore retain the neutral world foot orientation.
    rest_world = world_joints(neutral_result)
    np.testing.assert_allclose(deepest[[10, 11]]-deepest[[7, 8]],
                               rest_world[[10, 11]]-rest_world[[7, 8]], atol=5e-7)
    report = {'status': 'passed', 'anatomical_forward_anchor': 'actual SMPL ankle-to-toe vectors',
              'sdk_toe_forward_cosine': toe_forward_cos,
              'former_unity_diagnostic_cross_up_left_was_reversed': True,
              'recorded_upper_body_replays': rows,
              'synthetic_full_body_squat_frames': 13,
              'synthetic_thigh_forward_m': thigh_forward,
              'pelvis_hips_knees_ankles_and_arms_preserved': True,
              'deprecated_calibrated_alias_preserves_upstream': True,
              'actual_smpl_converter_replayed': True,
              'actual_recorded_lower_body_tested': False,
              'live_pico_policy_balance_tested': False}
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
