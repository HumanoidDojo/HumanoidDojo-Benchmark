"""CPU-native R07 door clearance regression; never starts live teleoperation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import mujoco
import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, '/home/wbc/projects/humanoidbench')
from humanoidbench.env import SceneEnv
from g1_humanoidbench_bridge import SonicAdapter
from g1_humanoidbench_camera_mounts import attach_camera_mounts
from g1_humanoidbench_tasks import configure, spec


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setup(sonic_root, *, baseline=False):
    env = SceneEnv('retail', robot=True, task='R07')
    configure(env)
    if baseline:
        env.task['collision_geom_overrides'].pop(env.task['door_collision_profile']['display_geom'])
        env.task.pop('door_collision_profile')
    attach_camera_mounts(env)
    adapter = SonicAdapter(env, sonic_root)
    adapter.initialize(None)
    return env, adapter


def door_ids(env):
    m = env.model
    joint = m.joint('R06_hinge_joint').id
    return (int(m.jnt_bodyid[joint]), int(m.jnt_qposadr[joint]),
            int(m.jnt_dofadr[joint]))


def observe_contacts(env, pairs):
    m, d = env.model, env.data
    door, _, _ = door_ids(env)
    for contact in d.contact:
        geoms = [int(contact.geom1), int(contact.geom2)]
        bodies = [int(m.geom_bodyid[g]) for g in geoms]
        if door not in bodies:
            continue
        names = [m.geom(g).name for g in geoms]
        key = ' / '.join(names)
        row = pairs.setdefault(key, {
            'geoms': names, 'bodies': [m.body(b).name for b in bodies],
            'min_distance_m': float(contact.dist), 'count': 0,
            'first_time_s': float(d.time), 'last_time_s': float(d.time),
        })
        row['min_distance_m'] = min(row['min_distance_m'], float(contact.dist))
        row['last_time_s'] = float(d.time)
        row['count'] += 1


def rollout(env, duration, *, handle_force_N=0.):
    """External force at the handle is the only optional physical input."""
    m, d = env.model, env.data
    body, q, v = door_ids(env)
    joint = m.joint('R06_hinge_joint').id
    site = m.site('R06_hinge_grasp').id
    samples, pairs = [], {}
    angles, speeds, constraint_torques = [], [], []
    steps = int(round(duration/m.opt.timestep))
    for index in range(steps+1):
        observe_contacts(env, pairs)
        angles.append(float(np.rad2deg(d.qpos[q])))
        speeds.append(float(d.qvel[v]))
        constraint_torques.append(float(d.qfrc_constraint[v]))
        if index % max(1, int(round(.1/m.opt.timestep))) == 0 or index == steps:
            samples.append({'time_s': float(d.time), 'angle_deg': angles[-1],
                            'velocity_rad_s': speeds[-1]})
        if index == steps:
            break
        d.qfrc_applied[:] = 0.
        if handle_force_N:
            tangent = np.cross(d.xaxis[joint], d.site_xpos[site]-d.xanchor[joint])
            tangent /= np.linalg.norm(tangent)
            mujoco.mj_applyFT(m, d, handle_force_N*tangent, np.zeros(3),
                             d.site_xpos[site], body, d.qfrc_applied)
        env.step()
    d.qfrc_applied[:] = 0.
    warnings = {mujoco.mjtWarning(i).name: int(w.number)
                for i, w in enumerate(d.warning) if w.number}
    robot_contacts = [row for row in pairs.values()
                      if any(name.startswith('g1_') for name in row['bodies'])]
    return {
        'duration_s': duration, 'handle_force_N': handle_force_N,
        'force_method': 'mj_applyFT at the moving grasp site along the hinge tangent; no pose or velocity writes',
        'angle_min_deg': min(angles), 'angle_max_deg': max(angles),
        'final_angle_deg': angles[-1],
        'max_abs_velocity_rad_s': max(map(abs, speeds)),
        'max_abs_constraint_torque_Nm': max(map(abs, constraint_torques)),
        'max_contact_penetration_m': max([max(0., -r['min_distance_m'])
                                          for r in pairs.values()] or [0.]),
        'door_contact_pairs': list(pairs.values()), 'robot_door_contacts': robot_contacts,
        'finite': bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()),
        'warnings': warnings, 'samples': samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE/'r07-final-fixes-validation-20261119/door_physics.json')
    parser.add_argument('--sonic-root', type=Path,
                        default=Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl'))
    args = parser.parse_args()
    source = Path('/home/wbc/projects/humanoidbench/scenes/retail/scene_g1.xml')
    source_before = sha(source)
    source_model = mujoco.MjModel.from_xml_path(str(source))
    baseline, baseline_adapter = setup(args.sonic_root, baseline=True)
    try:
        before = rollout(baseline, 5.)
    finally:
        baseline.close()
    env, adapter = setup(args.sonic_root)
    try:
        m, d = env.model, env.data
        body, q, v = door_ids(env)
        source_body = source_model.body('R06_hinge').id
        source_joint = source_model.joint('R06_hinge_joint').id
        source_v = int(source_model.jnt_dofadr[source_joint])
        joint = m.joint('R06_hinge_joint').id
        invariants = {
            'source_xml_unchanged': source_before == sha(source),
            'door_mass_inertia_unchanged': all(np.array_equal(getattr(m, field)[body],
                                                           getattr(source_model, field)[source_body])
                for field in ('body_mass', 'body_ipos', 'body_inertia', 'body_iquat')),
            'joint_unchanged': all(np.array_equal(getattr(m, field)[joint],
                                                getattr(source_model, field)[source_joint])
                for field in ('jnt_axis', 'jnt_pos', 'jnt_range', 'jnt_stiffness', 'jnt_limited'))
                and all(np.array_equal(getattr(m, field)[v], getattr(source_model, field)[source_v])
                for field in ('dof_damping', 'dof_armature', 'dof_frictionloss')),
            'door_collision_retained': all(
                np.array_equal(getattr(m, field)[g], getattr(source_model, field)[source_model.geom(m.geom(g).name).id])
                for g in range(m.ngeom) if m.geom_bodyid[g] == body
                for field in ('geom_contype', 'geom_conaffinity', 'geom_pos', 'geom_quat', 'geom_size')),
            'r01_destination_retained': env.task['objects'] == ['R06_hinge', 'R12', 'R01']
                and env.task['goals']['placement']['R01']['support_geom'] == env.task['checkout_placement']['support_geom'],
            'other_task_not_modified': env.task['door_collision_profile']['display_geom'] not in spec('retail', 'R08').get('collision_geom_overrides', {}),
        }
        display = m.geom(env.task['door_collision_profile']['display_geom']).id
        frame = m.geom(env.task['door_collision_profile']['door_frame_geom']).id
        initial_gap = float(mujoco.mj_geomDistance(m, d, display, frame, .1, None))
        initial_contacts = {}
        observe_contacts(env, initial_contacts)
        passive = [rollout(env, 5.)]
        for _ in range(2):
            env.reset()
            adapter.initialize(None)
            passive.append(rollout(env, 5.))
        env.reset()
        adapter.initialize(None)
        pushed = rollout(env, 1., handle_force_N=1.)
        released = rollout(env, .5)
        checks = dict(invariants,
            baseline_reproduces_initial_self_opening=before['angle_max_deg'] > 6.,
            baseline_has_no_robot_door_contact=not before['robot_door_contacts'],
            closed_display_frame_clearance=initial_gap > .0004,
            no_initial_door_penetration=all(row['min_distance_m'] >= -1e-8 for row in initial_contacts.values()),
            no_passive_self_opening=all(row['angle_max_deg'] < .01 and row['angle_min_deg'] > -.01
                                         and row['max_abs_velocity_rad_s'] < 1e-5 for row in passive),
            no_passive_robot_door_contact=all(not row['robot_door_contacts'] for row in passive),
            external_handle_force_opens_door=pushed['final_angle_deg'] > 45.,
            all_finite_and_warning_free=all(row['finite'] and not row['warnings']
                                           for row in [before, *passive, pushed, released]),
            final_source_xml_unchanged=source_before == sha(source))
        report = {
            'method': 'CPU-native full R07 task model; original display proxy baseline versus corrected task proxy. No DDS, GUI or live-control processes.',
            'source_xml': str(source), 'source_xml_sha256': source_before,
            'profile': env.task['door_collision_profile'],
            'effective_proxy': {'name': env.task['door_collision_profile']['display_geom'], 'pos': m.geom_pos[display].tolist(),
                                'half_size': m.geom_size[display].tolist()},
            'initial_display_frame_gap_m': initial_gap,
            'initial_door_contacts': list(initial_contacts.values()),
            'baseline_5s': before, 'corrected_5s_resets': passive,
            'external_handle_push_1s': pushed, 'release_after_push_0_5s': released,
            'checks': checks, 'passed': all(checks.values()),
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
        print(json.dumps({'passed': report['passed'], 'checks': checks, 'report': str(args.out),
                          'baseline_max_deg': before['angle_max_deg'],
                          'corrected_max_deg': max(row['angle_max_deg'] for row in passive),
                          'push_final_deg': pushed['final_angle_deg'], 'gap_m': initial_gap}, indent=2))
        if not report['passed']:
            raise SystemExit(1)
    finally:
        env.close()


if __name__ == '__main__':
    main()
