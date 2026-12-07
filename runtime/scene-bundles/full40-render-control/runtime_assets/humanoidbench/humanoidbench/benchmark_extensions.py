"""Read-only physical predicates shared by task execution and benchmark scoring."""
import itertools
import math

import mujoco
import numpy as np


def outside_drawer(model, data, geometry, goal):
    """Require the entire prop collision envelope to clear the moving cavity."""
    bid = model.body(goal['drawer']).id
    rotation = data.xmat[bid].reshape(3, 3)
    lo, hi = geometry.bounds(goal['object'])
    corners = np.array([rotation.T @ (np.array(p)-data.xpos[bid])
                        for p in itertools.product(*zip(lo, hi))])
    lower, upper = corners.min(0), corners.max(0)
    cavity_lo, cavity_hi = np.array(goal['local_min']), np.array(goal['local_max'])
    clear = bool(np.any(upper < cavity_lo-.01) or np.any(lower > cavity_hi+.01))
    return clear, dict(fully_outside_drawer=clear, object_drawer_local_bounds=[lower.tolist(), upper.tolist()])


def physical_ray(model, data, origin, axis, *, bodyexclude=-1, max_distance=math.inf,
                 geom_ids=None):
    """Intersect collision proxies along a unit ray, ignoring display opacity.

    MuJoCo's scene ray query skips transparent geoms. Our group 2 proxies are
    intentionally transparent because separate meshes provide the appearance,
    so optical occlusion must query their actual geometry directly. This query
    leaves the model, simulation state and collision masks unchanged. A render
    mirror can supply its original collision IDs after changing display groups.
    """
    ids = (np.flatnonzero(model.geom_group == 2) if geom_ids is None
           else np.asarray(geom_ids, dtype=np.int32))
    ids = ids[model.geom_bodyid[ids] != bodyexclude]
    if not len(ids):
        return -1., -1
    origin, axis = np.asarray(origin, dtype=float), np.asarray(axis, dtype=float)
    # Cull bounded geoms with their conservative world-space bounding spheres.
    # Planes remain candidates because their radius is not a finite bound.
    relative = data.geom_xpos[ids] - origin
    projection = relative @ axis
    radius = model.geom_rbound[ids]
    perpendicular2 = np.einsum('ij,ij->i', relative, relative) - projection**2
    possible = ((projection + radius >= 0) & (projection - radius <= max_distance)
                & (perpendicular2 <= radius**2 + 1e-12))
    possible |= model.geom_type[ids] == mujoco.mjtGeom.mjGEOM_PLANE
    nearest, hit = math.inf, -1
    for gid in ids[possible]:
        kind = int(model.geom_type[gid])
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            distance = mujoco.mj_rayMesh(model, data, int(gid), origin, axis)
        elif kind == mujoco.mjtGeom.mjGEOM_HFIELD:
            distance = mujoco.mj_rayHfield(model, data, int(gid), origin, axis)
        else:
            distance = mujoco.mju_rayGeom(data.geom_xpos[gid], data.geom_xmat[gid],
                                          model.geom_size[gid], origin, axis, kind)
        if 0 <= distance <= max_distance and distance < nearest:
            nearest, hit = float(distance), int(gid)
    return (nearest, hit) if hit >= 0 else (-1., -1)


def barcode_alignment(model, data, goal, *, geom_ids=None):
    """Read an authored barcode only along the scanner's unobstructed optical ray.

    The barcode value is attached to the visible encoded label. This sensor is
    geometric, so RGB rendering quality does not change the read in either engine.
    """
    scanner, box = model.body(goal['scanner']).id, model.body(goal['box']).id
    sr, br = data.xmat[scanner].reshape(3, 3), data.xmat[box].reshape(3, 3)
    origin = data.xpos[scanner] + sr @ np.array(goal['optical_origin'])
    axis = sr @ np.array(goal['optical_axis']); axis /= np.linalg.norm(axis)
    center = data.xpos[box] + br @ np.array(goal['barcode_center'])
    normal = br @ np.array(goal['barcode_normal']); normal /= np.linalg.norm(normal)
    incidence = float(-axis @ normal)
    ev = dict(optical_origin=origin.tolist(), optical_axis=axis.tolist(), incidence_cos=incidence,
              barcode_value=goal['barcode_value'], barcode_body=goal['box'], line_of_sight=False)
    if incidence < math.cos(math.radians(goal.get('max_incidence_deg', 45.))):
        return False, dict(ev, rejection='backface_or_incidence')
    distance = float((center-origin) @ normal / (axis @ normal))
    ev['distance_m'] = distance
    if not goal.get('min_distance_m', .04) <= distance <= goal.get('max_distance_m', .45):
        return False, dict(ev, rejection='range')
    hit = origin + distance*axis
    offset = br.T @ (hit-center)
    u, v = np.array(goal['barcode_u']), np.array(goal['barcode_v'])
    uv = np.array([offset @ u, offset @ v]); half = np.array(goal['barcode_size'])/2
    ev.update(label_uv_m=uv.tolist(), hit_point=hit.tolist())
    # A small interior margin avoids counting a ray grazing the label's edge.
    if np.any(np.abs(uv) > half-.003):
        return False, dict(ev, rejection='label_miss')
    ray_distance, geom = physical_ray(model, data, origin, axis, bodyexclude=scanner,
                                     max_distance=distance + .008, geom_ids=geom_ids)
    # The printed label sits just above the actual box collider. The first
    # collision must belong to that box and coincide with the label plane.
    visible = bool(geom >= 0 and int(model.geom_bodyid[geom]) == box
                   and abs(ray_distance-distance) <= .008)
    ev.update(line_of_sight=visible, ray_distance_m=ray_distance,
              first_hit_body=model.body(int(model.geom_bodyid[geom])).name if geom >= 0 else None)
    return visible, dict(ev, rejection=None if visible else 'occluded_or_no_box')


class BarcodeRead:
    """A consecutive optical dwell produces one latched read, reset per episode."""
    def __init__(self):
        self.last_time = None
        self.previous_valid = False
        self.duration = 0.
        self.success = False
        self.read_evidence = None

    def update(self, now, valid, evidence, dwell_s=.5):
        if self.last_time is not None and now < self.last_time:
            raise ValueError('Barcode sensor requires reset after simulation reset')
        delta = 0. if self.last_time is None else now-self.last_time
        # Missing a sensor frame breaks consecutive dwell; duplicate reads do
        # not accrue time (phase and terminal may sample the same timestamp).
        if now != self.last_time:
            if not valid or not self.previous_valid or delta > .15:
                self.duration = 0.
            else:
                self.duration += delta
            self.previous_valid = bool(valid)
            self.last_time = float(now)
        if valid and self.duration+1e-9 >= dwell_s and not self.success:
            self.success = True
            self.read_evidence = dict(evidence, read_sim_time_s=float(now), dwell_s=self.duration)
        return self.success, dict(evidence, scan_latched=self.success,
                                  scan_dwell_s=self.duration, required_scan_dwell_s=dwell_s,
                                  successful_read=self.read_evidence)
