"""Select physical mechanisms by authored task work areas, not target IDs alone."""
from functools import lru_cache
import copy
import xml.etree.ElementTree as ET
import numpy as np


@lru_cache(maxsize=4)
def _source(scene, revision, xml_mtime):
    from humanoidbench.env import SceneEnv
    return SceneEnv(scene, robot=False)


def region_profile(scene, row):
    from humanoidbench.env import ROOT
    path = ROOT/'scenes'/scene/'scene.xml'
    env = _source(scene, row['source_sha256'], path.stat().st_mtime_ns)
    env.task = copy.deepcopy(row)
    env.reset()
    m, d = env.model, env.data
    root = ET.parse(path).getroot()
    roots = []
    owner = {}
    for b in range(1, m.nbody):
        parent = int(m.body_parentid[b])
        if parent in owner:
            owner[b] = owner[parent]
        elif m.body_jntnum[b]:
            owner[b] = b
            roots.append(b)
    def bounds(b):
        descendants = {b}
        for j in range(b+1, m.nbody):
            if int(m.body_parentid[j]) in descendants:
                descendants.add(j)
        ids = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in descendants
               and (m.geom_contype[g] or m.geom_conaffinity[g])]
        if not ids:
            return d.xpos[b].copy(), d.xpos[b].copy()
        centers = np.array([d.geom_xpos[g]+d.geom_xmat[g].reshape(3,3)@m.geom_aabb[g,:3] for g in ids])
        extents = np.array([np.abs(d.geom_xmat[g].reshape(3,3))@m.geom_aabb[g,3:] for g in ids])
        return (centers-extents).min(0), (centers+extents).max(0)
    # Compile a common envelope for every reset, so a randomized prop does
    # not enter an area whose surrounding mechanisms were made visual-only.
    # This is deterministic and shared by physics and both render mirrors.
    from g1_spatial_randomization import load_config, task_rule
    spatial = load_config()
    spatial_rule = task_rule(scene, row['id'], spatial)
    spatial_padding = 0.
    for group in spatial_rule['groups']:
        lo, hi = bounds(m.body(group['anchor']).id)
        radius = float(np.linalg.norm((hi-lo)[:2]/2))
        profile = spatial['profiles'][group['profile']]
        displacement = (np.sqrt(2)*profile['xy_m']
                        + 2*np.sin(np.deg2rad(profile['yaw_deg'])/2)*radius)
        spatial_padding = max(spatial_padding, float(displacement))
    regions = []
    # 60 cm around the whole source/destination footprint includes adjacent
    # stock, container contents and supports across all shelf heights.
    anchors = set(row['objects']) | set(row.get('reset', {}))
    # Expand a picked object to its supporting furniture station: selecting
    # one shelf bottle activates its shelf row, not just a radius around it.
    station_anchors = set()
    for name in sorted(anchors):
        lo, hi = bounds(m.body(name).id)
        midpoint = (lo+hi)/2
        candidates = []
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g]);bn = m.body(b).name
            if b in owner or not (m.geom_contype[g] or m.geom_conaffinity[g]):continue
            if bn == 'Architecture' or bn.lower().startswith(('tile_', 'floor', 'wall')):continue
            rot = d.geom_xmat[g].reshape(3,3)
            center = d.geom_xpos[g]+rot@m.geom_aabb[g,:3]
            extent = np.abs(rot)@m.geom_aabb[g,3:]
            a, z = center-extent, center+extent
            if (min(extent[:2])>.10 and extent[2]<.10
                    and -.025 <= lo[2]-z[2] <= .6
                    and np.all(midpoint[:2]>=a[:2]-.02) and np.all(midpoint[:2]<=z[:2]+.02)):
                candidates.append((float(z[2]),bn))
        if candidates:station_anchors.add(max(candidates)[1])
    anchors |= station_anchors
    for name in sorted(anchors):
        b = m.body(name).id
        lo, hi = bounds(b)
        regions.append({'anchor': name, 'min_xy': (lo[:2]-.6-spatial_padding).tolist(),
                        'max_xy': (hi[:2]+.6+spatial_padding).tolist()})
    if row.get('robot_spawn'):
        center = np.asarray(row['robot_spawn']['xy'], dtype=float)
        padding = float(spatial['robot']['radius_m']) + .4
        regions.append({'anchor': 'g1_spatial_spawn_envelope',
                        'min_xy': (center-padding).tolist(),
                        'max_xy': (center+padding).tolist()})
    for name, goal in row.get('goals', {}).get('push', {}).items():
        if 'position_xy' in goal:
            b = m.body(name).id
            lo, hi = bounds(b)
            delta = np.array(goal['position_xy'])-d.xpos[b,:2]
            regions.append({'anchor': name+'_push_corridor',
                'min_xy': (np.minimum(lo[:2],lo[:2]+delta)-.4-spatial_padding).tolist(),
                'max_xy': (np.maximum(hi[:2],hi[:2]+delta)+.4+spatial_padding).tolist()})
    active = set()
    for b in roots:
        lo, hi = bounds(b)
        if any(np.all(hi[:2]>=r['min_xy']) and np.all(lo[:2]<=r['max_xy']) for r in regions):
            active.add(b)
    for name in anchors:
        b = m.body(name).id
        if b in owner:active.add(owner[b])
    # Keep both ends of a mechanical coupling together (e.g. trash pedal/lid).
    changed = True
    while changed:
        changed = False
        for eq in root.findall('equality/joint'):
            ids = {owner.get(int(m.jnt_bodyid[m.joint(eq.get(k)).id]))
                   for k in ('joint1','joint2') if eq.get(k)}-{None}
            if ids & active and not ids <= active:
                active |= ids;changed = True
    inactive = set(roots)-active
    visual = sorted(m.body(b).name for b in inactive)
    inactive_joints = {m.joint(j).name for j in range(m.njnt) if owner.get(int(m.jnt_bodyid[j])) in inactive}
    row['visual_only_bodies'] = visual
    row['visual_only_joint_poses'] = {n:v for n,v in row.get('joint_reset',{}).items() if n in inactive_joints}
    row['joint_reset'] = {n:v for n,v in row.get('joint_reset',{}).items() if n not in inactive_joints}
    row['physics_profile'] = {'mode':'operation_regions',
        'factory_background_physics':'task_selective' if scene=='factory' else 'not_applicable',
        'active_props':sorted(m.body(b).name for b in active),
        'visual_only_props':visual,'operation_regions':regions,'support_stations':sorted(station_anchors),'region_margin_m':.6,
        'spatial_randomization_envelope_m': spatial_padding,
        'robot_spawn_radius_m': spatial['robot']['radius_m'],
        'scope':'All movable mechanisms intersecting source/destination work areas and push corridors; fixed structural collisions retained'}
