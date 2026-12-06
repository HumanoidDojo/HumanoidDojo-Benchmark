"""Seeded, geometry-checked spatial resets without modifying model/assets.

Only configured movable free roots (and their articulated/flex state) and the
G1 root are transformed. The nominal state is always the current scene reset,
after the optional adapter has applied its normal startup pose/floor alignment.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

CONFIG_PATH = Path(__file__).parent / "configs/g1_spatial_randomization.json"


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text())


def task_rule(scene: str, task: str, config: dict | None = None) -> dict:
    row = copy.deepcopy((config or load_config())["tasks"].get(task))
    if not row or row["scene"] != scene:
        raise ValueError(f"No spatial randomization rule for {scene}/{task}")
    return row


def sample_robot_delta(rng, radius=None, yaw_limit_deg=None):
    """Sample XY uniformly in disk area, with independent uniform world yaw."""
    if radius is None or yaw_limit_deg is None:
        defaults = load_config()['robot']
        radius = defaults['radius_m'] if radius is None else radius
        yaw_limit_deg = defaults['yaw_deg'] if yaw_limit_deg is None else yaw_limit_deg
    r = float(radius) * np.sqrt(rng.random())
    angle = rng.uniform(-np.pi, np.pi)
    return np.array([r*np.cos(angle), r*np.sin(angle),
                     np.deg2rad(rng.uniform(-yaw_limit_deg, yaw_limit_deg))])


def _sha(array) -> str:
    return hashlib.sha256(np.asarray(array, dtype="<f8").tobytes()).hexdigest()


def _yaw_rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def _quat_left_yaw(quat, yaw):
    out = np.empty(4)
    mujoco.mju_mulQuat(out, np.array([np.cos(yaw/2), 0., 0., np.sin(yaw/2)]), quat)
    return out / np.linalg.norm(out)


class SpatialRandomizationError(RuntimeError):
    """A reset could not produce a valid candidate within the fixed budget."""
    def __init__(self, message, manifest):
        super().__init__(message)
        self.manifest = manifest


class SpatialRandomizer:
    def __init__(self, env, seed=None, enabled=True):
        self.env = env
        self.enabled = bool(enabled)
        self.master_seed = None if seed is None else int(seed)
        self._rng = np.random.default_rng(self.master_seed)
        self.episode_index = 0
        self.config = load_config()
        self.config_sha256 = hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()
        self.model = env.model
        self.data = env.data
        self._descendants = {}

    def _body(self, name):
        b = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if b < 0:
            raise ValueError(f"Missing configured spatial body: {name}")
        return b

    def _desc(self, body):
        if body not in self._descendants:
            ids = {int(body)}
            for b in range(int(body)+1, self.model.nbody):
                if int(self.model.body_parentid[b]) in ids:
                    ids.add(b)
            self._descendants[body] = ids
        return self._descendants[body]

    def _free_joint(self, body):
        m = self.model
        js = range(int(m.body_jntadr[body]), int(m.body_jntadr[body]+m.body_jntnum[body]))
        free = [j for j in js if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        if len(free) != 1:
            raise ValueError(f"Configured movable root is not active/free: {m.body(body).name}")
        return free[0]

    def _geom_bounds(self, geom):
        m, d = self.model, self.data
        if m.geom_type[geom] == mujoco.mjtGeom.mjGEOM_PLANE:
            return np.array([-np.inf, -np.inf, d.geom_xpos[geom, 2]]), np.array([np.inf, np.inf, d.geom_xpos[geom, 2]])
        center = d.geom_xpos[geom] + d.geom_xmat[geom].reshape(3, 3) @ m.geom_aabb[geom, :3]
        extent = np.abs(d.geom_xmat[geom].reshape(3, 3)) @ m.geom_aabb[geom, 3:]
        return center-extent, center+extent

    def _bounds(self, bodies, flexes=()):
        m, d = self.model, self.data
        parts = [self._geom_bounds(g) for g in range(m.ngeom)
                 if int(m.geom_bodyid[g]) in bodies and (m.geom_contype[g] or m.geom_conaffinity[g])]
        for f in flexes:
            a, n = int(m.flex_vertadr[f]), int(m.flex_vertnum[f])
            verts = d.flexvert_xpos[a:a+n]
            parts.append((verts.min(0)-m.flex_radius[f], verts.max(0)+m.flex_radius[f]))
        if not parts:
            raise ValueError("Configured spatial group has no active collision geometry")
        return np.min([p[0] for p in parts], axis=0), np.max([p[1] for p in parts], axis=0)

    def _safe_support(self, group):
        """Require a whole collision footprint and COM inside a fixed top face.

        A transported contact point alone can remain on a narrow rail while
        most of an object overhangs it. Collision-local bounding boxes give a
        conservative footprint in the actual support-box frame (not a world
        AABB of the support, which could admit points outside a rotated rail).
        This stricter policy is opt-in per group; other task rules are unchanged.
        """
        policy = group.get("safe_support")
        if not policy:
            return True, None
        m, d = self.model, self.data
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, policy["geom"])
        if (g < 0 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX
                or not (m.geom_contype[g] or m.geom_conaffinity[g])):
            return False, {"reason": "invalid_safe_support", "anchor": group["anchor"]}
        rotation = d.geom_xmat[g].reshape(3, 3)
        if not np.allclose(rotation[:, 2], [0., 0., 1.], atol=1e-6):
            return False, {"reason": "safe_support_not_horizontal", "anchor": group["anchor"]}
        signs = np.array([[x, y, z] for x in (-1., 1.) for y in (-1., 1.) for z in (-1., 1.)])
        points = []
        for other in range(m.ngeom):
            if int(m.geom_bodyid[other]) not in group["bodies"] or not (m.geom_contype[other] or m.geom_conaffinity[other]):
                continue
            local = m.geom_aabb[other, :3]+signs*m.geom_aabb[other, 3:]
            world = local@d.geom_xmat[other].reshape(3, 3).T+d.geom_xpos[other]
            points.append((world-d.geom_xpos[g])@rotation)
        if not points or group.get("flexes"):
            return False, {"reason": "safe_support_requires_rigid_collision_geometry", "anchor": group["anchor"]}
        points = np.concatenate(points)
        lo, hi = points.min(0), points.max(0)
        footprint_clearance = np.r_[m.geom_size[g, :2]+lo[:2], m.geom_size[g, :2]-hi[:2]]
        bodies = np.array(sorted(group["bodies"]), dtype=int)
        mass = m.body_mass[bodies]
        if mass.sum() <= 0:
            return False, {"reason": "safe_support_missing_mass", "anchor": group["anchor"]}
        com_world = np.average(d.xipos[bodies], axis=0, weights=mass)
        com = (com_world-d.geom_xpos[g])@rotation
        com_clearance = np.r_[m.geom_size[g, :2]+com[:2], m.geom_size[g, :2]-com[:2]]
        gap = float(lo[2]-m.geom_size[g, 2])
        detail = {"anchor": group["anchor"], "support_geom": m.geom(g).name,
                  "footprint_min_clearance_m": float(footprint_clearance.min()),
                  "com_min_clearance_m": float(com_clearance.min()),
                  "bottom_gap_m": gap, "com_world_m": com_world.tolist(),
                  "footprint_support_local_min_m": lo.tolist(), "footprint_support_local_max_m": hi.tolist()}
        if footprint_clearance.min() < policy["footprint_margin_m"]:
            return False, {"reason": "unsafe_support_footprint", **detail}
        if com_clearance.min() < policy["com_margin_m"]:
            return False, {"reason": "unsafe_support_com", **detail}
        if not -policy["height_tolerance_m"] <= gap <= policy["max_bottom_gap_m"]:
            return False, {"reason": "unsafe_support_height", **detail}
        body = self._body(group["anchor"])
        axis = d.xmat[body].reshape(3, 3)@np.asarray(policy["head_axis_local"], dtype=float)
        wanted = np.asarray(policy["head_direction_world"], dtype=float)
        alignment = float(axis@wanted/(np.linalg.norm(axis)*np.linalg.norm(wanted)))
        detail["head_alignment"] = alignment
        if alignment < policy["head_alignment_min"]:
            return False, {"reason": "unsafe_head_direction", **detail}
        return True, detail

    def _flexes(self, anchor):
        names = (anchor, anchor+"_volume")
        return [f for f in range(self.model.nflex)
                if self.model.flex(f).name in names or self.model.flex(f).name.startswith(anchor+"_volume_")]

    def _resolve_groups(self, rule):
        m = self.model
        groups = []
        reserved = {self._body(row["anchor"]) for row in rule["groups"]}
        for row in rule["groups"]:
            group = copy.deepcopy(row)
            b = self._body(group["anchor"])
            self._free_joint(b)
            roots = [b]
            bodies = set(self._desc(b))
            flexes = self._flexes(group["anchor"])
            if group.get("include_contents"):
                lo, hi = self._bounds(bodies, flexes)
                margin = self.config["validation"]["contents_margin_m"]
                # Keep separate free props resting in/on a moved carrier in its
                # rigid transform. Never take another explicitly sampled source.
                for other in range(1, m.nbody):
                    if other in bodies or other in reserved or m.body(other).name.startswith("g1_"):
                        continue
                    js = range(int(m.body_jntadr[other]), int(m.body_jntadr[other]+m.body_jntnum[other]))
                    if not any(m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE for j in js):
                        continue
                    ob = self._desc(other)
                    try:
                        a, z = self._bounds(ob)
                    except ValueError:
                        continue
                    inside_xy = np.all(a[:2] >= lo[:2]-margin) and np.all(z[:2] <= hi[:2]+margin)
                    above = a[2] >= lo[2]-.02 and a[2] <= hi[2]+.08
                    if inside_xy and above:
                        roots.append(other)
                        bodies |= ob
            # Flex vertices may be independent sliding bodies outside the root.
            external = set()
            for f in flexes:
                a, n = int(m.flex_vertadr[f]), int(m.flex_vertnum[f])
                vertex_bodies = set(map(int, m.flex_vertbodyid[a:a+n]))
                if 0 in vertex_bodies:
                    raise ValueError(f"Cannot move world-pinned flex without changing its rest geometry: {m.flex(f).name}")
                external |= vertex_bodies - bodies
            bodies |= external
            group.update(roots=roots, bodies=bodies, flexes=flexes, external_flex_bodies=external)
            groups.append(group)
        for i, group in enumerate(groups):
            if any(group["bodies"] & other["bodies"] for other in groups[:i]):
                raise ValueError("Spatial groups overlap; use one explicit carrier group")
        return groups

    def _contact_endpoint(self, contact, side):
        geom = int(contact.geom1 if side == 0 else contact.geom2)
        if geom >= 0:
            return ("geom", geom), {int(self.model.geom_bodyid[geom])}
        f = int(contact.flex[side])
        if f < 0:
            return ("unknown", geom), set()
        a, n = int(self.model.flex_vertadr[f]), int(self.model.flex_vertnum[f])
        return ("flex", f), set(map(int, self.model.flex_vertbodyid[a:a+n]))

    def _contacts(self):
        rows = []
        for c in self.data.contact:
            one, bs1 = self._contact_endpoint(c, 0)
            two, bs2 = self._contact_endpoint(c, 1)
            key = tuple(sorted((one, two)))
            rows.append((key, float(c.dist), bs1, bs2, np.asarray(c.pos).copy(), np.asarray(c.frame[:3]).copy()))
        return rows

    def _support(self, group, contacts, moving_bodies):
        """Capture actual support contact points, then geometrical gap fallback.

        Support membership stays fixed. Candidate points must still lie on the
        same active support surface at the same height; no independent Z noise.
        """
        m = self.model
        bodies = group["bodies"]
        result = []
        for key, dist, bs1, bs2, point, normal in contacts:
            if abs(normal[2]) < .5 or dist > .02:
                continue
            one = bool(bs1 & bodies)
            two = bool(bs2 & bodies)
            if one == two:
                continue
            external_endpoint = next((endpoint for endpoint in key if endpoint[0] == "geom"
                                      and int(m.geom_bodyid[endpoint[1]]) not in bodies), None)
            if external_endpoint is None:
                continue
            g = external_endpoint[1]
            if int(m.geom_bodyid[g]) in moving_bodies or m.body(m.geom_bodyid[g]).name.startswith("g1_"):
                continue
            lo, hi = self._geom_bounds(g)
            if point[2] < hi[2]-.04:
                continue  # Side/ceiling contact is not supporting the object.
            result.append({"geom": g, "point": point, "height": float(hi[2]), "gap": 0.})
        if result:
            return result
        lo, hi = self._bounds(bodies, group["flexes"])
        center = (lo+hi)/2
        choices = []
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            if b in moving_bodies or m.body(b).name.startswith("g1_") or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            a, z = self._geom_bounds(g)
            gap = lo[2]-z[2]
            if -.025 <= gap <= self.config["validation"]["support_max_gap_m"] and np.all(center[:2] >= a[:2]) and np.all(center[:2] <= z[:2]):
                choices.append((abs(gap), g, z[2], gap))
        if not choices:
            raise ValueError(f"No nominal environment support found for {group['anchor']}")
        _, g, height, gap = min(choices)
        return [{"geom": g, "point": np.array([*center[:2], height]), "height": float(height), "gap": float(gap)}]

    def _pose_snapshot(self, groups, robot):
        names = {self.model.body(root).name for group in groups for root in group["roots"]}
        if robot is not None:
            names.add("g1_pelvis")
        return {name: {"position": self.data.xpos[self._body(name)].tolist(),
                       "quaternion": self.data.xquat[self._body(name)].tolist()}
                for name in sorted(names)}

    def _snapshot(self, groups, robot):
        return {"qpos_sha256": _sha(self.data.qpos), "qvel_sha256": _sha(self.data.qvel),
                "poses": self._pose_snapshot(groups, robot)}

    def _move_group(self, group, delta, qpos, qvel):
        m, d = self.model, self.data
        anchor = self._body(group["anchor"])
        pivot = d.xpos[anchor].copy()
        rotation = _yaw_rotation(delta[2])
        shift = np.array([delta[0], delta[1], 0.])
        original_positions = {b: d.xpos[b].copy() for b in group["external_flex_bodies"]}
        for body in group["roots"]:
            j = self._free_joint(body)
            a, v = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
            d.qpos[a:a+3] = pivot+rotation@(qpos[a:a+3]-pivot)+shift
            d.qpos[a+3:a+7] = _quat_left_yaw(qpos[a+3:a+7], delta[2])
            d.qvel[v:v+3] = rotation@qvel[v:v+3]
            # Free-joint angular velocity is local to the body: its components
            # remain unchanged under a world-yaw rigid transform.
        for body, old in original_positions.items():
            joints = list(range(int(m.body_jntadr[body]), int(m.body_jntadr[body]+m.body_jntnum[body])))
            if len(joints) != 3 or any(m.jnt_type[j] != mujoco.mjtJoint.mjJNT_SLIDE for j in joints):
                raise ValueError(f"Unsupported external flex vertex DOFs: {m.body(body).name}")
            axes = d.xaxis[joints].T
            change = pivot+rotation@(old-pivot)+shift-old
            increments = np.linalg.solve(axes, change)
            for j, value in zip(joints, increments):
                d.qpos[m.jnt_qposadr[j]] = qpos[m.jnt_qposadr[j]]+value
            velocities = rotation@(axes@qvel[m.jnt_dofadr[joints]])
            d.qvel[m.jnt_dofadr[joints]] = np.linalg.solve(axes, velocities)
        return {"dx_m": float(delta[0]), "dy_m": float(delta[1]), "yaw_rad": float(delta[2]), "pivot": pivot.tolist()}

    def _validate_candidate(self, nominal, candidate_groups):
        m, d = self.model, self.data
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            return False, {"reason": "nonfinite_state"}
        for joint in range(m.njnt):
            kind = m.jnt_type[joint]
            if kind not in (mujoco.mjtJoint.mjJNT_FREE, mujoco.mjtJoint.mjJNT_BALL):
                continue
            address = int(m.jnt_qposadr[joint])+(3 if kind == mujoco.mjtJoint.mjJNT_FREE else 0)
            norm = float(np.linalg.norm(d.qpos[address:address+4]))
            if abs(norm-1.) > 1e-6:
                return False, {"reason": "invalid_quaternion", "joint": m.joint(joint).name, "norm": norm}
        cfg = self.config["validation"]
        affected = nominal["affected"]
        for key, distance, bs1, bs2, _, _ in self._contacts():
            if not ((bs1 | bs2) & affected):
                continue
            before = nominal["contact_min"].get(key)
            allowed = -cfg["new_penetration_m"] if before is None else min(0., before)-cfg["existing_penetration_extra_m"]
            if distance < allowed:
                return False, {"reason": "new_or_deeper_collision", "pair": [list(x) for x in key],
                               "distance_m": distance, "baseline_distance_m": before, "allowed_distance_m": allowed}
        safe_support = []
        for group, delta in candidate_groups:
            body = self._body(group["anchor"])
            pivot = nominal["pivots"][group["anchor"]]
            # Derive the transform from the actual MuJoCo state, not from the
            # requested random delta: displaced/unsupported states must fail
            # even when supplied metadata claims a harmless XY perturbation.
            rotation = d.xmat[body].reshape(3, 3) @ nominal["rotations"][group["anchor"]].T
            actual_pivot = d.xpos[body]
            valid = False
            for support in nominal["supports"][group["anchor"]]:
                g = support["geom"]
                point = actual_pivot+rotation@(support["point"]-pivot)
                lo, hi = self._geom_bounds(g)
                margin = cfg["support_horizontal_margin_m"]
                if np.all(point[:2] >= lo[:2]+margin) and np.all(point[:2] <= hi[:2]-margin) and abs(point[2]-support["height"]) <= cfg["support_height_tolerance_m"]:
                    valid = True
                    break
            if not valid:
                return False, {"reason": "lost_nominal_support", "anchor": group["anchor"]}
            valid, detail = self._safe_support(group)
            if not valid:
                return False, detail
            if detail is not None:
                safe_support.append(detail)
        result = {"reason": "accepted", "checked_affected_bodies": len(affected),
                  "support_groups": len(candidate_groups), "contact_policy": "pairwise_baseline_with_bounded_extra_penetration"}
        if safe_support:
            result["safe_support"] = safe_support
        return True, result

    def reset(self, adapter=None, spawn=None):
        self.env.reset()
        if adapter is not None:
            adapter.initialize(spawn)
        elif spawn is not None:
            raise ValueError("spawn requires an adapter to preserve its startup/floor alignment rules")
        self.model, self.data = self.env.model, self.env.data
        self._descendants.clear()
        m, d = self.model, self.data
        task = self.env.task or {}
        task_id = task.get("id")
        rule = task_rule(self.env.scene, task_id, self.config)
        episode_seed = int(self._rng.integers(0, np.iinfo(np.int64).max))
        index = self.episode_index
        self.episode_index += 1
        manifest = {"schema_version": 1, "enabled": self.enabled, "master_seed": self.master_seed,
                    "episode_index": index, "episode_seed": episode_seed,
                    "case_id": f"{self.env.scene}-{task_id}-{index:06d}-{episode_seed}",
                    "scene": self.env.scene, "task": task_id, "config_sha256": self.config_sha256,
                    "config_revision": self.config.get("revision"),
                    "sampling_limits": {"robot": copy.deepcopy(self.config['robot']),
                                        "profiles": copy.deepcopy(self.config['profiles'])},
                    "source_sha256": task.get("source_sha256"), "profile": rule["classification"],
                    "rule": rule, "rejections": [], "attempt_count": 0}
        source_xml = getattr(self.env, "xml_path", None)
        if source_xml is not None and Path(source_xml).is_file():
            manifest["source_xml_sha256"] = hashlib.sha256(Path(source_xml).read_bytes()).hexdigest()
        manifest["model_dimensions"] = {"nq": int(m.nq), "nv": int(m.nv), "nbody": int(m.nbody), "nflex": int(m.nflex)}
        self.env.spatial_randomization = manifest
        try:
            groups = self._resolve_groups(rule)
            robot_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "g1_pelvis")
            robot = self._free_joint(robot_id) if robot_id >= 0 else None
            manifest["nominal"] = self._snapshot(groups, robot)
            if not self.enabled:
                manifest.update(status="disabled", resolved=self._snapshot(groups, robot), validation={"reason": "disabled_nominal"}, groups=[])
                return manifest
            qpos, qvel = d.qpos.copy(), d.qvel.copy()
            contacts = self._contacts()
            moving = set().union(*(g["bodies"] for g in groups)) if groups else set()
            affected = moving | (self._desc(robot_id) if robot is not None else set())
            contact_min = {}
            for key, dist, *_ in contacts:
                contact_min[key] = min(dist, contact_min.get(key, float("inf")))
            robot_group = ({"anchor": "g1_pelvis", "bodies": self._desc(robot_id), "flexes": []}
                           if robot is not None else None)
            support_groups = groups + ([robot_group] if robot_group is not None else [])
            nominal = {"qpos": qpos, "qvel": qvel, "affected": affected, "contact_min": contact_min,
                       "pivots": {g["anchor"]: d.xpos[self._body(g["anchor"])].copy() for g in groups},
                       "rotations": {g["anchor"]: d.xmat[self._body(g["anchor"])].reshape(3, 3).copy() for g in support_groups},
                       "supports": {g["anchor"]: self._support(g, contacts, moving) for g in support_groups}}
            if robot_group is not None:
                nominal["pivots"]["g1_pelvis"] = d.xpos[robot_id].copy()
            manifest["groups"] = [{"anchor": g["anchor"], "profile": g["profile"],
                                    "members": [m.body(b).name for b in g["roots"]],
                                    "flexes": [m.flex(f).name for f in g["flexes"]],
                                    "support_geoms": sorted({m.geom(s["geom"]).name for s in nominal["supports"][g["anchor"]]})}
                                   for g in groups]
            rng = np.random.default_rng(episode_seed)
            for attempt in range(1, int(self.config["validation"]["max_attempts"])+1):
                d.qpos[:] = qpos
                d.qvel[:] = qvel
                mujoco.mj_forward(m, d)
                deltas = []
                samples = []
                for group in groups:
                    profile = self.config["profiles"][group["profile"]]
                    if "xy_axis_limits_m" in profile:
                        limits = np.asarray(profile["xy_axis_limits_m"], dtype=float)
                        if limits.shape != (2,) or not np.isfinite(limits).all() or np.any(limits < 0) or np.any(limits > profile["xy_m"]):
                            raise ValueError("Invalid per-axis spatial sampling limits")
                        xy = rng.uniform(-limits, limits)
                    else:
                        xy = rng.uniform(-profile["xy_m"], profile["xy_m"], 2)
                    yaw = np.deg2rad(rng.uniform(-profile["yaw_deg"], profile["yaw_deg"]))
                    delta = np.array([*xy, yaw])
                    samples.append((group, delta))
                    deltas.append(self._move_group(group, delta, qpos, qvel))
                root_delta = sample_robot_delta(rng, self.config["robot"]["radius_m"], self.config["robot"]["yaw_deg"])
                if robot is not None:
                    a = int(m.jnt_qposadr[robot])
                    d.qpos[a:a+2] = qpos[a:a+2]+root_delta[:2]
                    d.qpos[a+3:a+7] = _quat_left_yaw(qpos[a+3:a+7], root_delta[2])
                    samples.append((robot_group, root_delta))
                mujoco.mj_forward(m, d)
                proximity = getattr(self.env, 'proximity_collision', None)
                if proximity is not None:
                    proximity.update()
                    mujoco.mj_forward(m, d)
                valid, details = self._validate_candidate(nominal, samples)
                manifest["attempt_count"] = attempt
                if valid:
                    manifest.update(status="accepted", resolved=self._snapshot(groups, robot), validation=details,
                                    robot_delta={"dx_m": float(root_delta[0]), "dy_m": float(root_delta[1]), "yaw_rad": float(root_delta[2])},
                                    group_deltas=deltas)
                    return manifest
                manifest["rejections"].append({"attempt": attempt, **details})
            # Leave the failed candidate visible for diagnosis; the caller must
            # not start an episode after this exception.
            manifest.update(status="rejected", resolved=self._snapshot(groups, robot),
                            validation={"reason": "attempt_budget_exhausted"})
            raise SpatialRandomizationError(f"No valid spatial state for {self.env.scene}/{task_id} after {manifest['attempt_count']} attempts", manifest)
        except SpatialRandomizationError:
            raise
        except Exception as error:
            manifest.update(status="error", error=f"{type(error).__name__}: {error}")
            raise SpatialRandomizationError(f"Spatial reset failed for {self.env.scene}/{task_id}: {error}", manifest) from error
