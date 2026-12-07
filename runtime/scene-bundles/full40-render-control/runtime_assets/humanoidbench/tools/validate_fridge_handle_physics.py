"""Validate fridge-door dynamics through real torque and fixed-force replay.

The full environment model is read without changing physical configuration.
Writes only the requested output directory. No robot task success is claimed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import mujoco
import numpy as np


JOINTS = {
    "reference_apartment": ["fridge_door_0_joint", "fridge_door_1_joint"],
    "retail": ["R06_hinge_joint", "R06_hinge_001_joint", "R06_hinge_002_joint"],
}
PHASES = [
    ("settle", 0.10), ("open", 1.50), ("hold_open", 0.60),
    ("release_open", 0.50), ("close", 1.50),
    ("hold_closed", 0.60), ("release_closed", 0.50),
]


def object_name(model, kind, index):
    return mujoco.mj_id2name(model, kind, int(index)) or f"unnamed_{int(index)}"


def warnings(data):
    return {mujoco.mjtWarning(i).name: int(w.number)
            for i, w in enumerate(data.warning) if w.number}


def finite(data):
    return bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all())


def descendants(model, body):
    mask = np.zeros(model.nbody, dtype=bool)
    mask[body] = True
    for index in range(body + 1, model.nbody):
        mask[index] = mask[int(model.body_parentid[index])]
    return mask


def observe_contacts(model, data, target_mask, phase, pairs):
    """Observe contacts MuJoCo actually enables, without overriding filters."""
    if not data.ncon:
        return
    a, b = data.contact.geom1, data.contact.geom2
    selected = np.flatnonzero(target_mask[a] ^ target_mask[b])
    for index in selected:
        contact = data.contact[int(index)]
        ga, gb = int(contact.geom1), int(contact.geom2)
        if not target_mask[ga]:
            ga, gb = gb, ga
        row = pairs.setdefault((ga, gb), {
            "target_geom": object_name(model, mujoco.mjtObj.mjOBJ_GEOM, ga),
            "other_geom": object_name(model, mujoco.mjtObj.mjOBJ_GEOM, gb),
            "target_body": object_name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[ga]),
            "other_body": object_name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[gb]),
            "minimum_contact_distance_m": float(contact.dist),
            "maximum_penetration_m": max(0.0, -float(contact.dist)),
            "observed_contact_records": 0,
            "first_time_s": float(data.time), "last_time_s": float(data.time), "phases": [],
        })
        row["observed_contact_records"] += 1
        row["minimum_contact_distance_m"] = min(row["minimum_contact_distance_m"], float(contact.dist))
        row["maximum_penetration_m"] = max(row["maximum_penetration_m"], -float(contact.dist))
        row["last_time_s"] = float(data.time)
        if phase not in row["phases"]:
            row["phases"].append(phase)


def exclusions(model, target_bodies):
    output = []
    for signature in model.exclude_signature:
        a, b = int(signature) >> 16, int(signature) & 65535
        if target_bodies[a] or target_bodies[b]:
            output.append([object_name(model, mujoco.mjtObj.mjOBJ_BODY, a),
                           object_name(model, mujoco.mjtObj.mjOBJ_BODY, b)])
    return output


def run_joint(model, scene, joint_name, output, max_torque):
    started = time.monotonic()
    joint = model.joint(joint_name)
    qi, vi = int(joint.qposadr[0]), int(joint.dofadr[0])
    target_bodies = descendants(model, int(model.jnt_bodyid[int(joint.id)]))
    target_geoms = target_bodies[model.geom_bodyid]
    dt = float(model.opt.timestep)
    phases = [(phase, int(round(duration / dt))) for phase, duration in PHASES]
    steps = sum(count for _, count in phases)
    sample_every = max(1, int(round(0.01 / dt)))
    sample_steps = np.unique(np.r_[0, np.arange(sample_every, steps + 1, sample_every), steps])
    sample_set = set(map(int, sample_steps))
    torques = np.zeros(steps)
    phase_ids = np.zeros(steps, dtype=np.int8)
    angles, velocities = np.zeros(steps + 1), np.zeros(steps + 1)
    sampled_qpos, sampled_qvel, sampled_time = [], [], []
    contacts, initial_contacts, endpoints = {}, {}, []
    all_finite = True

    # Initialization is the only direct state assignment in either rollout.
    data = mujoco.MjData(model)
    data.qpos[qi] = max(0.0, float(joint.range[0]))
    mujoco.mj_forward(model, data)
    initial_qpos, initial_qvel = data.qpos.copy(), data.qvel.copy()
    angles[0], velocities[0] = data.qpos[qi], data.qvel[vi]
    observe_contacts(model, data, target_geoms, "initial", initial_contacts)
    sampled_qpos.append(data.qpos.copy()); sampled_qvel.append(data.qvel.copy())
    sampled_time.append(float(data.time))
    open_target = float(joint.range[1]) - np.deg2rad(6.0)
    kp, kd = 6.0, 1.1
    step = 0
    for phase_id, (phase, count) in enumerate(phases):
        start = float(data.qpos[qi])
        goal = open_target if phase in ("open", "hold_open") else 0.0
        for index in range(count):
            force = 0.0
            if phase in ("open", "close"):
                u = min((index + 1) / count, 1.0)
                weight = u * u * (3.0 - 2.0 * u)
                weight_vel = 6.0 * u * (1.0 - u) / (count * dt)
                target = start + (goal - start) * weight
                target_vel = (goal - start) * weight_vel
                force = np.clip(kp * (target - data.qpos[qi]) + kd * (target_vel - data.qvel[vi]), -max_torque, max_torque)
            elif phase in ("hold_open", "hold_closed"):
                force = np.clip(kp * (goal - data.qpos[qi]) - kd * data.qvel[vi], -max_torque, max_torque)
            torques[step], phase_ids[step] = force, phase_id
            data.qfrc_applied[:] = 0.0
            data.qfrc_applied[vi] = force
            mujoco.mj_step(model, data)
            step += 1
            all_finite &= finite(data)
            if not all_finite:
                raise RuntimeError(f"Nonfinite state in {scene} {joint_name}, step {step}")
            angles[step], velocities[step] = data.qpos[qi], data.qvel[vi]
            observe_contacts(model, data, target_geoms, phase, contacts)
            if step in sample_set:
                sampled_qpos.append(data.qpos.copy()); sampled_qvel.append(data.qvel.copy())
                sampled_time.append(float(data.time))
        endpoints.append({"phase": phase, "time_s": float(data.time),
                          "angle_deg": float(np.rad2deg(data.qpos[qi])),
                          "velocity_rad_s": float(data.qvel[vi]),
                          "applied_torque_Nm": float(data.qfrc_applied[vi])})
    primary_warnings = warnings(data)

    # Fresh MjData receives the first run's exact dense force sequence. It does
    # not recompute the controller or assign states during replay.
    replay = mujoco.MjData(model)
    replay.qpos[:] = initial_qpos
    replay.qvel[:] = initial_qvel
    mujoco.mj_forward(model, replay)
    replay_qpos, replay_qvel = [replay.qpos.copy()], [replay.qvel.copy()]
    replay_finite = True
    for index, force in enumerate(torques):
        replay.qfrc_applied[:] = 0.0
        replay.qfrc_applied[vi] = force
        mujoco.mj_step(model, replay)
        replay_finite &= finite(replay)
        if index + 1 in sample_set:
            replay_qpos.append(replay.qpos.copy()); replay_qvel.append(replay.qvel.copy())
    qpos, qvel = np.asarray(sampled_qpos), np.asarray(sampled_qvel)
    replay_qpos, replay_qvel = np.asarray(replay_qpos), np.asarray(replay_qvel)
    qpos_error = float(np.max(np.abs(replay_qpos - qpos)))
    qvel_error = float(np.max(np.abs(replay_qvel - qvel)))
    replay_warnings = warnings(replay)
    penetration = max([row["maximum_penetration_m"] for row in contacts.values()] or [0.0])
    initial_penetration = max([row["maximum_penetration_m"] for row in initial_contacts.values()] or [0.0])
    by_phase = {row["phase"]: row for row in endpoints}
    checks = {
        "opens_at_least_60_deg": by_phase["hold_open"]["angle_deg"] >= 60.0,
        "closes_within_5_deg": abs(by_phase["release_closed"]["angle_deg"]) <= 5.0,
        "all_qpos_qvel_finite": all_finite and replay_finite,
        "no_numerical_warnings": not primary_warnings and not replay_warnings,
        "fixed_torque_replay_matches": qpos_error <= 1e-10 and qvel_error <= 1e-10,
        "enabled_target_contacts_within_2mm": penetration <= 0.002,
    }
    filename = f"{scene}__{joint_name}"
    np.savez_compressed(output / f"{filename}.npz", timestep_s=dt, torque_Nm=torques,
                        phase_index=phase_ids, angle_rad=angles, velocity_rad_s=velocities,
                        sample_step=sample_steps, sample_time_s=np.asarray(sampled_time),
                        qpos=qpos, qvel=qvel, replay_qpos=replay_qpos, replay_qvel=replay_qvel)
    result = {
        "scene": scene, "joint": joint_name,
        "full_environment_model_without_robot": True, "nq": model.nq, "nv": model.nv,
        "method": "qfrc_applied torque only after initialization; fresh MjData replay of identical dense torque sequence",
        "joint_limits_deg": np.rad2deg(joint.range).tolist(),
        "joint_damping_Nm_s_rad": float(model.dof_damping[vi]),
        "joint_frictionloss_Nm": float(model.dof_frictionloss[vi]),
        "pd_kp_Nm_rad": kp, "pd_kd_Nm_s_rad": kd,
        "maximum_allowed_torque_Nm": max_torque,
        "maximum_applied_torque_Nm": float(np.max(np.abs(torques))),
        "elapsed_simulation_s": float(data.time), "elapsed_wall_s": time.monotonic() - started,
        "angle_min_deg": float(np.rad2deg(np.min(angles))),
        "angle_max_deg": float(np.rad2deg(np.max(angles))),
        "upper_limit_overshoot_deg": max(0.0, float(np.rad2deg(np.max(angles) - joint.range[1]))),
        "lower_limit_overshoot_deg": max(0.0, float(np.rad2deg(joint.range[0] - np.min(angles)))),
        "phases": endpoints, "warning_counts_primary": primary_warnings,
        "warning_counts_replay": replay_warnings, "replay_full_state_samples": len(qpos),
        "replay_max_abs_qpos_error": qpos_error, "replay_max_abs_qvel_error": qvel_error,
        "initial_maximum_enabled_contact_penetration_m": initial_penetration,
        "maximum_enabled_target_contact_penetration_m": penetration,
        "initial_enabled_target_contacts": list(initial_contacts.values()),
        "enabled_target_contact_pairs": list(contacts.values()),
        "explicit_target_body_contact_exclusions": exclusions(model, target_bodies),
        "contact_scope": "Only enabled contacts are observed. Parent-child, welded-body and explicit excluded pairs can be filtered; excluded pairs require a separate geometric sweep.",
        "checks": checks, "passed": all(checks.values()),
        "trajectory": str(output / f"{filename}.npz"),
    }
    (output / f"{filename}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"scene": scene, "joint": joint_name, "passed": result["passed"],
                      "max_deg": result["angle_max_deg"], "final_deg": endpoints[-1]["angle_deg"],
                      "max_penetration_m": penetration, "replay_qpos_error": qpos_error,
                      "wall_s": result["elapsed_wall_s"]}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, help="Isolated baseline directory containing SCENE.xml")
    parser.add_argument("--scene", action="append", choices=list(JOINTS))
    parser.add_argument("--joint", action="append", help="Optional exact joint-name filter")
    parser.add_argument("--max-torque", type=float, default=1.5)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    models, results = [], []
    for scene in args.scene or list(JOINTS):
        path = args.model_dir / f"{scene}.xml" if args.model_dir else args.root / "scenes" / scene / "scene.xml"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        model = mujoco.MjModel.from_xml_path(str(path))
        models.append({"scene": scene, "path": str(path), "sha256": digest,
                       "timestep_s": float(model.opt.timestep)})
        for joint in JOINTS[scene]:
            if not args.joint or joint in args.joint:
                results.append(run_joint(model, scene, joint, args.out, args.max_torque))
    report = {"root": str(args.root), "mujoco_version": mujoco.__version__, "models": models,
              "scope": "Asset dynamics through joint torques; no robot grasp or complete task execution is claimed.",
              "passed": bool(results) and all(row["passed"] for row in results), "results": results}
    (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "results": len(results),
                      "report": str(args.out / "report.json")}), flush=True)


if __name__ == "__main__":
    main()
