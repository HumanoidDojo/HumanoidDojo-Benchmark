"""Check the two fridge-handle revisions and their aligned engine exports.

Run with the HumanoidBench Python environment after build_from_blender.py has
finished for reference_apartment and retail. This script only reads scene
assets; its sole output is the requested JSON validation report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import traceback

import mujoco
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics


SCENES = ("reference_apartment", "retail")
DOORS = ("fridge_door_0", "fridge_door_1")
RETAIL_HANDLES = ("retail_c368", "retail_c602", "retail_c659")
POSE_TOLERANCE = 3e-5
MIRROR_TOLERANCE = 1e-5
PENETRATION_TOLERANCE = 0.002
SWEEP_SAMPLES = 45


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Validation:
    def __init__(self, root: Path):
        self.root = root
        self.report = {
            "root": str(root),
            "status": "running",
            "scope": (
                "Saved-source provenance, common exported geometry, 20 authored "
                "task resets and sampled apartment-handle clearance. "
                "No robot manipulation policy or continuous collision test."
            ),
            "tolerances": {
                "body_transform_max_component_error": POSE_TOLERANCE,
                "dual_position_m": MIRROR_TOLERANCE,
                "dual_rotation_rad": MIRROR_TOLERANCE,
                "allowed_handle_penetration_m": PENETRATION_TOLERANCE,
            },
            "checks": [],
            "scenes": [],
            "errors": [],
        }

    def check(self, name: str, passed: bool, **details) -> None:
        self.report["checks"].append(
            {"name": name, "passed": bool(passed), **details}
        )

    def capture_error(self, phase: str, exc: Exception) -> None:
        self.report["errors"].append(
            {"phase": phase, "error": str(exc), "traceback": traceback.format_exc()}
        )

    def exported_scene(self, scene: str) -> dict:
        folder = self.root / "isaac_assets" / scene
        manifest = json.loads((folder / "authoring_manifest.json").read_text())
        native = json.loads((folder / "native_interactions.json").read_text())
        authored = json.loads(
            (self.root / "scenes" / scene / "task40_authoring.json").read_text()
        )
        dual = json.loads((folder / "dual_render.json").read_text())
        source = self.root / "source" / "blender_master" / f"{scene}.blend"
        hashes = {
            "saved_blender": digest(source),
            "authoring_manifest": manifest["source_sha256"],
            "native_interactions": native["source_sha256"],
            "task_authoring": authored["source_sha256"],
            "dual_render": dual["source_sha256"],
        }
        self.check(f"{scene}: common saved-source hash", len(set(hashes.values())) == 1,
                   hashes=hashes)
        asset_hashes = {"native.usdc": digest(folder / "native.usdc")}
        expected_hashes = {"native.usdc": dual["native_sha256"]}
        for name in ("scene.xml", "scene_g1.xml"):
            asset_hashes[name] = digest(self.root / "scenes" / scene / name)
            expected_hashes[name] = dual["mjcf_sha256"][name]
        self.check(f"{scene}: dual-render asset hashes", asset_hashes == expected_hashes,
                   actual=asset_hashes, expected=expected_hashes)

        model = mujoco.MjModel.from_xml_path(
            str(self.root / "scenes" / scene / "scene.xml")
        )
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        stage = Usd.Stage.Open(str(folder / "native.usdc"))
        if stage is None:
            raise ValueError(f"Cannot open native USD for {scene}")
        cache = UsdGeom.XformCache()
        transforms = []
        for body in manifest["bodies"]:
            bid = model.body(body["id"]).id
            expected = np.asarray(body["world_matrix"], dtype=float)
            mujoco_pose = np.eye(4)
            mujoco_pose[:3, :3] = data.xmat[bid].reshape(3, 3)
            mujoco_pose[:3, 3] = data.xpos[bid]
            prim = stage.GetPrimAtPath("/World/Bodies/" + body["id"])
            if not prim:
                raise ValueError(f"Missing native USD body: {scene}/{body['id']}")
            usd_pose = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=float).T
            transforms.append({
                "body": body["id"],
                "mujoco_max_component_error": float(np.max(np.abs(mujoco_pose - expected))),
                "native_max_component_error": float(np.max(np.abs(usd_pose - expected))),
            })
        worst = sorted(
            transforms,
            key=lambda row: max(row["mujoco_max_component_error"],
                                row["native_max_component_error"]),
            reverse=True,
        )
        max_error = max(
            (max(row["mujoco_max_component_error"], row["native_max_component_error"])
             for row in transforms), default=0.0
        )
        self.check(f"{scene}: Blender/MuJoCo/native body transforms",
                   max_error < POSE_TOLERANCE, body_count=len(transforms),
                   max_component_error=max_error, worst_bodies=worst[:5])
        counts = {
            "manifest": sum(len(body["collisions"]) for body in manifest["bodies"]),
            "native_usd": sum(prim.HasAPI(UsdPhysics.CollisionAPI)
                              for prim in stage.Traverse()),
            "mujoco_group_2": int(np.count_nonzero(model.geom_group == 2)),
        }
        self.check(f"{scene}: common collision-shape counts",
                   len(set(counts.values())) == 1, counts=counts)
        row = {"scene": scene, "source_sha256": hashes["saved_blender"],
               "body_count": len(transforms), "collision_counts": counts}
        self.report["scenes"].append(row)
        return {"model": model, "data": data, "manifest": manifest, "row": row}

    def task_resets(self, scene: str, row: dict) -> int:
        from humanoidbench.dual_engine import DualEngine
        from humanoidbench.tasks import catalog, spec

        stage = Usd.Stage.Open(
            str(self.root / "isaac_assets" / scene / "dual_render.usdc")
        )
        if stage is None:
            raise ValueError(f"Cannot open dual-render USD for {scene}")
        engine = DualEngine(scene, stage, robot=True)
        results = []
        try:
            for task in catalog():
                if scene not in task["scenes"]:
                    continue
                engine.env.task = spec(scene, task["id"])
                engine.reset()
                error = engine.pose_error()
                finite = bool(np.isfinite(engine.env.data.qpos).all()
                              and np.isfinite(engine.env.data.qvel).all())
                warnings = sum(int(warning.number) for warning in engine.env.data.warning)
                passed = (finite and warnings == 0
                          and error["position_m"] < MIRROR_TOLERANCE
                          and error["rotation_rad"] < MIRROR_TOLERANCE
                          and error.get("deformed_vertices_m", 0) < MIRROR_TOLERANCE)
                result = {"task": task["id"], "passed": passed,
                          "finite": finite, "warnings": warnings, "pose_error": error}
                results.append(result)
                self.check(f"{scene}/{task['id']}: authored reset and DualEngine pose",
                           passed, **{key: value for key, value in result.items()
                                      if key not in ("task", "passed")})
        finally:
            engine.close()
        row["task_resets"] = results
        return len(results)

    def retail_handles(self, model) -> None:
        handles = []
        for name in RETAIL_HANDLES:
            gid = model.geom(name).id
            # These exported proxies are boxes, with their long axis in local Z.
            length = float(2 * model.geom_size[gid, 2])
            center = float(model.geom_pos[gid, 2])
            passed = (model.geom_group[gid] == 2
                      and model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX
                      and abs(length - 0.57) < 2e-6 and abs(center - 0.955) < 2e-6)
            handle = {"geom": name,
                      "body": model.body(int(model.geom_bodyid[gid])).name,
                      "length_m": length, "local_center_z_m": center}
            handles.append(handle)
            self.check(f"retail: {name} length and center", passed, **handle)
        self.check("retail: three matching handle lengths",
                   np.ptp([handle["length_m"] for handle in handles]) < 2e-6,
                   handles=handles)
        self.report["retail_handles"] = handles

    def apartment_handle_sweep(self, model, data) -> None:
        handle_ids = []
        by_door = {}
        for door in DOORS:
            expected = {f"{door}_curved_pull_{index:02d}" for index in range(32)}
            bid = model.body(door).id
            gids = [int(gid) for gid in np.flatnonzero(
                (model.geom_bodyid == bid) & (model.geom_group == 2)
                & (model.geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE)
            )]
            names = {model.geom(gid).name for gid in gids}
            self.check(f"apartment: {door} 32 curved-pull capsules",
                       names == expected, capsule_count=len(gids),
                       missing=sorted(expected - names), unexpected=sorted(names - expected))
            handle_ids.extend(gids)
            by_door[door] = gids
        self.check("apartment: 64 curved-pull capsule segments",
                   len(handle_ids) == 64, capsule_count=len(handle_ids))
        if any(len(by_door[door]) != 32 for door in DOORS):
            raise ValueError("Sweep requires 32 handle capsules on each apartment fridge door")

        joint_ids = [model.joint(door + "_joint").id for door in DOORS]
        qpos_ids = [int(model.jnt_qposadr[joint]) for joint in joint_ids]
        close = [float(np.clip(0, *model.jnt_range[joint])) for joint in joint_ids]
        opened = [float(model.jnt_range[joint, 1]) for joint in joint_ids]
        collision_ids = [int(gid) for gid in np.flatnonzero(model.geom_group == 2)]
        pairs = [(handle, other) for handle in handle_ids for other in collision_ids
                 if model.geom_bodyid[handle] != model.geom_bodyid[other]]
        patterns = ("left_only", "right_only", "both")
        rows, violations, nearest = [], {}, None
        for pattern in patterns:
            for index, fraction in enumerate(np.linspace(0, 1, SWEEP_SAMPLES)):
                angles = close.copy()
                for side in range(2):
                    if pattern == "both" or (pattern == "left_only" and side == 0) \
                            or (pattern == "right_only" and side == 1):
                        angles[side] += float(fraction) * (opened[side] - close[side])
                mujoco.mj_resetData(model, data)
                data.qpos[qpos_ids] = angles
                mujoco.mj_forward(model, data)
                minimum = 0.05
                closest = None
                for handle, other in pairs:
                    # Query geometry directly: contact excludes and collision
                    # masks deliberately do not remove any other-body pair.
                    distance = float(mujoco.mj_geomDistance(
                        model, data, handle, other, 0.05, None
                    ))
                    if not np.isfinite(distance):
                        raise ValueError("Non-finite direct geometry distance")
                    if distance < minimum:
                        minimum = distance
                        closest = (handle, other)
                    if distance < -PENETRATION_TOLERANCE:
                        pair = (handle, other)
                        previous = violations.get(pair)
                        if previous is None or distance < previous["distance_m"]:
                            violations[pair] = self.sweep_pair(
                                model, handle, other, distance, pattern, index, angles
                            )
                if closest is not None and (nearest is None or minimum < nearest["distance_m"]):
                    nearest = self.sweep_pair(model, *closest, minimum, pattern, index, angles)
                rows.append({"pattern": pattern, "sample": index,
                             "joint_angles_deg": np.degrees(angles).tolist(),
                             "minimum_distance_m_capped_at_0_05": minimum})
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        failures = sorted(violations.values(), key=lambda row: row["distance_m"])
        result = {
            "samples_per_pattern": SWEEP_SAMPLES,
            "patterns": list(patterns),
            "total_sampled_poses": len(rows),
            "capsule_count": len(handle_ids),
            "other_geometry_group": 2,
            "only_exclusion": "Geometries belonging to the same body",
            "direct_geometry_distance_ignores_contact_excludes": True,
            "pairs_per_pose": len(pairs),
            "direct_distance_queries": len(pairs) * len(rows),
            "distance_query_cap_m": 0.05,
            "minimum_distance_m_capped_at_0_05": min(
                row["minimum_distance_m_capped_at_0_05"] for row in rows
            ),
            "allowed_penetration_m": PENETRATION_TOLERANCE,
            "violating_pair_count": len(failures),
            "worst_pair": nearest,
            "worst_violating_pairs": failures[:25],
            "poses": rows,
        }
        self.report["apartment_handle_sweep"] = result
        self.check("apartment: sampled curved-handle other-body clearance",
                   not failures, sampled_poses=len(rows),
                   violating_pair_count=len(failures), worst_pair=nearest)

    @staticmethod
    def sweep_pair(model, handle: int, other: int, distance: float,
                   pattern: str, index: int, angles: list[float]) -> dict:
        return {
            "handle_geom": model.geom(handle).name,
            "handle_body": model.body(int(model.geom_bodyid[handle])).name,
            "other_geom": model.geom(other).name,
            "other_body": model.body(int(model.geom_bodyid[other])).name,
            "distance_m": distance,
            "pattern": pattern,
            "sample": index,
            "joint_angles_deg": np.degrees(angles).tolist(),
        }

    def run(self) -> bool:
        total_tasks = 0
        for scene in SCENES:
            try:
                exported = self.exported_scene(scene)
            except Exception as exc:
                self.capture_error(f"{scene}: exported geometry", exc)
                continue
            try:
                total_tasks += self.task_resets(scene, exported["row"])
            except Exception as exc:
                self.capture_error(f"{scene}: task reset mirror", exc)
            try:
                if scene == "retail":
                    self.retail_handles(exported["model"])
                else:
                    self.apartment_handle_sweep(exported["model"], exported["data"])
            except Exception as exc:
                self.capture_error(f"{scene}: handle geometry", exc)
            print(f"Checked {scene}", flush=True)
        self.check("20 authored task resets checked", total_tasks == 20,
                   task_count=total_tasks)
        passed = (not self.report["errors"]
                  and all(check["passed"] for check in self.report["checks"]))
        self.report["status"] = "passed" if passed else "failed"
        self.report["task_reset_count"] = total_tasks
        self.report["failed_checks"] = [check["name"] for check in self.report["checks"]
                                        if not check["passed"]]
        return passed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="HumanoidBench repository containing the rebuilt exports")
    parser.add_argument("--output", type=Path,
                        help="JSON report; defaults to artifacts/fridge_handle_revision/validation.json")
    args = parser.parse_args()
    root = args.root.resolve()
    output = (args.output or root / "artifacts/fridge_handle_revision/validation.json").resolve()
    sys.path.insert(0, str(root))
    from humanoidbench.env import ROOT
    if ROOT.resolve() != root:
        parser.error(f"Imported HumanoidBench root {ROOT} differs from --root {root}")
    validation = Validation(root)
    passed = validation.run()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(validation.report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": validation.report["status"], "report": str(output),
                      "failed_checks": validation.report["failed_checks"],
                      "errors": [error["phase"] for error in validation.report["errors"]]}))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
