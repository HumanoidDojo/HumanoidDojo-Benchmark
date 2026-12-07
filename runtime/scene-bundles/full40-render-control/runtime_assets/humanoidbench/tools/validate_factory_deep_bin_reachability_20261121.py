"""CPU joint-limited IK and authored collision checks; no robot policy/rollout."""
from pathlib import Path
import json
import math
import sys
import time
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'artifacts/task_expansion_20261121/factory'
OUT.mkdir(parents=True, exist_ok=True)
META = json.loads((ROOT/'scenes/factory/task40_authoring.json').read_text())
M = mujoco.MjModel.from_xml_path(str(ROOT/'scenes/factory/scene_g1.xml'))
D = mujoco.MjData(M)
BASE = int(M.jnt_qposadr[M.joint('g1_floating_base_joint').id])
PITCH = int(M.jnt_qposadr[M.joint('g1_waist_pitch_joint').id])
PARTS = ['F31_part_4_2', 'F31_part_5_2', 'F31_part_6_0', 'F31_part_4_0', 'F31_part_5_0']
JOINTS = ['shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw']
RNG = np.random.default_rng(20261121)
BASE_X = 8.12
WAIST_PITCH = .18
BASE_Y_OFFSET = .16


def reset(part):
    mujoco.mj_resetData(M, D)
    bin_name = 'F31_bin_'+part.split('_')[2]
    bin_id = M.body(bin_name).id
    mujoco.mj_kinematics(M, D)
    D.qpos[BASE:BASE+3] = [BASE_X, D.xpos[bin_id, 1]+BASE_Y_OFFSET, M.qpos0[BASE+2]]
    D.qpos[BASE+3:BASE+7] = [1, 0, 0, 0]
    D.qpos[PITCH] = WAIST_PITCH
    mujoco.mj_forward(M, D)
    return bin_id


def collidable(body_ids):
    return [g for g in range(M.ngeom) if int(M.geom_bodyid[g]) in body_ids and (M.geom_contype[g] or M.geom_conaffinity[g])]


def children(root):
    found = {root}
    for b in range(root+1, M.nbody):
        if M.body_parentid[b] in found:
            found.add(b)
    return found


def distances(first, second):
    result = []
    for a in first:
        for b in second:
            value = float(mujoco.mj_geomDistance(M, D, a, b, 1., None))
            result.append((value, a, b))
    result.sort()
    return result


def pair(row):
    value, a, b = row
    return {'distance_m': value, 'robot_geom_id': a,
            'robot_body': M.body(int(M.geom_bodyid[a])).name,
            'scene_geom': M.geom(b).name,
            'scene_body': M.body(int(M.geom_bodyid[b])).name}


def solve(part, side, phi, initial):
    bin_id = reset(part)
    target_id = M.site(part+'_grasp').id
    target = D.site_xpos[target_id].copy()
    site = M.site('g1_'+side+'_grasp').id
    ids = [M.joint('g1_'+side+'_'+n+'_joint').id for n in JOINTS]
    qa = np.array([M.jnt_qposadr[j] for j in ids], dtype=int)
    lo, hi = M.jnt_range[ids].T
    down = np.array([0., 0., -1.])
    across = np.array([math.cos(phi), math.sin(phi), 0.])
    goal_rotation = np.column_stack([down, across, np.cross(down, across)])
    def residual(q):
        D.qpos[qa] = q
        mujoco.mj_kinematics(M, D)
        position = D.site_xpos[site]-target
        rotation = Rotation.from_matrix(goal_rotation@D.site_xmat[site].reshape(3, 3).T).as_rotvec()
        return np.r_[position, .12*rotation]
    opt = least_squares(residual, np.clip(initial, lo+1e-5, hi-1e-5), bounds=(lo+1e-5, hi-1e-5),
                        max_nfev=180, ftol=1e-9, xtol=1e-9, gtol=1e-9)
    residual(opt.x)
    mujoco.mj_forward(M, D)
    position_error = float(np.linalg.norm(D.site_xpos[site]-target))
    rotation_error = float(np.linalg.norm(Rotation.from_matrix(goal_rotation@D.site_xmat[site].reshape(3, 3).T).as_rotvec()))
    wrist = M.body('g1_'+side+'_wrist_roll_link').id
    hand_geoms = collidable(children(wrist))
    arm_geoms = collidable(children(M.body('g1_'+side+'_shoulder_pitch_link').id))
    bin_geoms = collidable({bin_id})
    box_distance = distances(hand_geoms, bin_geoms)
    arm_distance = distances(arm_geoms, bin_geoms)
    # All fixed nearby scene collisions: table, neighboring bins and wall.
    static_geoms = [g for g in range(M.ngeom) if M.body_weldid[M.geom_bodyid[g]] == 0
                    and (M.geom_contype[g] or M.geom_conaffinity[g])
                    and np.linalg.norm(D.geom_xpos[g]-target) < 1.3]
    static_distance = distances(arm_geoms, static_geoms)
    prop_distance = distances(hand_geoms, collidable({M.body(part).id}))
    row = {'part': part, 'bin': M.body(bin_id).name, 'side': side, 'palm_roll_about_down_axis_rad': phi,
           'base_xyz_m': D.qpos[BASE:BASE+3].tolist(), 'base_yaw_rad': 0., 'waist_pitch_rad': WAIST_PITCH,
           'target_grasp_world_m': target.tolist(), 'solved_grasp_world_m': D.site_xpos[site].tolist(),
           'position_error_m': position_error, 'orientation_error_rad': rotation_error,
           'joint_positions_rad': dict(zip((M.joint(j).name for j in ids), opt.x.tolist())),
           'joint_limit_margin_rad': float(np.min(np.r_[opt.x-lo, hi-opt.x])),
           'minimum_hand_to_source_box': pair(box_distance[0]),
           'minimum_arm_to_source_box': pair(arm_distance[0]),
           'minimum_arm_to_nearby_fixed_scene': pair(static_distance[0]),
           'minimum_hand_to_target_part': pair(prop_distance[0]),
           'source_box_penetrations': [pair(p) for p in box_distance if p[0] < -.001],
           'nearby_fixed_scene_penetrations': [pair(p) for p in static_distance if p[0] < -.001],
           'qpos': D.qpos.copy(), 'nfev': opt.nfev}
    row['pose_reaches_target'] = position_error < .01 and rotation_error < .12
    row['source_box_collision_free'] = arm_distance[0][0] >= -.001
    row['nearby_fixed_scene_collision_free'] = static_distance[0][0] >= -.001
    row['valid'] = row['pose_reaches_target'] and row['source_box_collision_free'] and row['nearby_fixed_scene_collision_free']
    return row


def run():
    global BASE_X, WAIST_PITCH
    rows=[]
    for part in PARTS:
        attempts=[]
        for BASE_X, WAIST_PITCH in [(8.12,.18),(8.20,.18),(8.20,.32),(8.26,.18),(8.26,.32),(8.20,.45)]:
            for side in ['right', 'left']:
                for phi in [math.pi/2, 0., math.pi, -math.pi/2]:
                    for initial in [np.array([-.8, -.15 if side=='right' else .15, 0., 1.0, 0., .3, 0.]), RNG.uniform(-1.5, 1.5, 7)]:
                        a=solve(part,side,phi,initial);attempts.append(a)
                        if a['valid']:
                            break
                    if attempts[-1]['valid']:
                        break
                if attempts[-1]['valid']:
                    break
            if attempts[-1]['valid']:
                break
        best=min(attempts,key=lambda a:(not a['valid'],not a['pose_reaches_target'],
                                      len(a['nearby_fixed_scene_penetrations']),
                                      a['position_error_m']+a['orientation_error_rad']*.1))
        state=best.pop('qpos');np.savez_compressed(OUT/(part+'_ik_pose.npz'),qpos=state)
        for a in attempts:a.pop('qpos',None)
        best['attempts_count']=len(attempts)
        best['attempts_summary']=[{k:a[k] for k in ['side','base_xyz_m','waist_pitch_rad','palm_roll_about_down_axis_rad','position_error_m','orientation_error_rad','valid','minimum_arm_to_source_box','minimum_arm_to_nearby_fixed_scene']} for a in attempts]
        rows.append(best)
        print(part,best['valid'],best['position_error_m'],best['minimum_arm_to_source_box'],flush=True)
        report={'status':'passed' if all(r['valid'] for r in rows) else 'needs_review',
                'scope':__doc__,'source_sha256':META['source_sha256'],
                'method':'Joint-limited 7-DOF arm least-squares IK at fixed pelvis/waist. Actual authored G1 collision meshes and grasp sites; independent mj_geomDistance against source-bin and nearby fixed collision geometry. State set explicitly; no controller/rollout/dynamics.',
                'contact_tolerance_m':.001,'position_tolerance_m':.01,'orientation_tolerance_rad':.12,
                'selected_parts':PARTS,'results':rows,'checks_complete':len(rows)==len(PARTS),
                'limitations':['Finger joints remain open; grasp force closure, control, balance and collision-free continuous approach are not certified.',
                               'Target-part contact is reported, not rejected. Other movable parts are not obstacles in this first geometric test; lower parts may require removing upper stock first.']}
        (OUT/'deep_bin_grasp_reachability.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == '__main__':run()
