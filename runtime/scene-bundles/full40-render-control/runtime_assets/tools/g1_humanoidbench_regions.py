"""Select physical mechanisms by authored task work areas, not target IDs alone."""
from functools import lru_cache
import copy
import json
import xml.etree.ElementTree as ET
import mujoco
import numpy as np

COMPACT_RETAIL_TASKS = frozenset({'R02', 'R04', 'R05', 'R07'})
COMPACT_FACTORY_TASKS = frozenset({'I09'})


@lru_cache(maxsize=4)
def _source(scene, revision, xml_mtime, shopping_cart=None):
    from humanoidbench.env import SceneEnv
    env = SceneEnv(scene, robot=False)
    if shopping_cart:
        # Region selection must see the same task-only carrier as physics.
        # Shared source XML and every other task retain their original model.
        from g1_humanoidbench_r10_cart import apply_mujoco
        root = ET.parse(env.xml_path).getroot()
        compiler = root.find('compiler')
        for node in root.findall('asset/*'):
            if node.get('file'):
                directory = compiler.get('meshdir' if node.tag == 'mesh' else 'texturedir', '')
                node.set('file', str((env.xml_path.parent/directory/node.get('file')).resolve()))
        compiler.attrib.pop('meshdir', None)
        compiler.attrib.pop('texturedir', None)
        apply_mujoco(root, {'id': 'R10', 'shopping_cart': json.loads(shopping_cart)})
        env.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
        env.data = mujoco.MjData(env.model)
        from humanoidbench.magnetic_board import MagneticBoard
        from humanoidbench.whiteboard import Whiteboard
        from humanoidbench.layout import snapshot_model
        env.magnet, env.whiteboard = MagneticBoard(env.model), Whiteboard(env.model)
        env._layout_base = snapshot_model(env.model)
        env.reset()
    return env


def region_profile(scene, row):
    from humanoidbench.env import ROOT
    path = ROOT/'scenes'/scene/'scene.xml'
    cart = json.dumps(row['shopping_cart'], sort_keys=True) if row.get('shopping_cart') else None
    env = _source(scene, row['source_sha256'], path.stat().st_mtime_ns, cart)
    env.task = copy.deepcopy(row)
    from g1_humanoidbench_scene_overrides import profile_reset
    env.task['reset'] = profile_reset(row)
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
    guards = set()
    compact = ((scene == 'retail' and row['id'] in COMPACT_RETAIL_TASKS)
               or (scene == 'factory' and row['id'] in COMPACT_FACTORY_TASKS))
    if compact:
        # Only task mechanisms need integration. Nearby stock can still block
        # hands/held objects without hundreds of falling, settling free joints.
        required = set(row['objects']) | set(row.get('reset', {}))
        required |= {g['anchor'] for g in spatial_rule['groups']}
        core = {owner[m.body(n).id] for n in required if m.body(n).id in owner}
        guards = active - core
        active = core
        preferred_total = max(4, len(core))
        row['dynamic_collision'] = {
            'guards': sorted(m.body(b).name for b in guards),
            'core': sorted(m.body(b).name for b in core),
            'preferred_total': preferred_total, 'activate_m': .16, 'release_m': .24,
            'safety_m': .04, 'update_interval_s': .02,
        }
    inactive = set(roots)-active-guards
    visual = sorted(m.body(b).name for b in inactive)
    inactive_joints = {m.joint(j).name for j in range(m.njnt) if owner.get(int(m.jnt_bodyid[j])) in inactive | guards}
    row['visual_only_bodies'] = visual
    row['visual_only_joint_poses'] = {n:v for n,v in row.get('joint_reset',{}).items() if n in inactive_joints}
    row['joint_reset'] = {n:v for n,v in row.get('joint_reset',{}).items() if n not in inactive_joints}
    row['physics_profile'] = {'mode':'compact_dynamic_regions' if compact else 'operation_regions',
        'factory_background_physics':'task_selective' if scene=='factory' else 'not_applicable',
        'active_props':sorted(m.body(b).name for b in active),
        'visual_only_props':visual,'operation_regions':regions,'support_stations':sorted(station_anchors),'region_margin_m':.6,
        'spatial_randomization_envelope_m': spatial_padding,
        'robot_spawn_radius_m': spatial['robot']['radius_m'],
        'scope':'All movable mechanisms intersecting source/destination work areas and push corridors; fixed structural collisions retained'}
    if compact:
        row['physics_profile'].update(
            collision_guards=row['dynamic_collision']['guards'], preferred_total=preferred_total,
            scope='Task mechanisms retain dynamics; nearby stock uses proximity-enabled static collision. '
                  f'Prefer <={preferred_total} mechanisms including guards; imminent/ongoing contacts override this budget. '
                  'Fixed structural collisions retained; guard stock cannot be picked up.')


class ProximityCollision:
    """Bound local contact work without ever removing an imminent contact.

    Guard stock is compiled as fixed collision geometry (BVH retained), then
    masked while distant. It never falls or teleports when switched. This is
    deliberately not a hard cap: simultaneous imminent contacts take priority.
    """
    def __init__(self, env):
        self.env, self.model, self.data = env, env.model, env.data
        self.config = env.task['dynamic_collision']
        m = self.model
        self.names = self.config['guards']
        groups = []
        for name in self.names:
            descendants = {m.body(name).id}
            for b in range(1, m.nbody):
                if int(m.body_parentid[b]) in descendants:
                    descendants.add(b)
            groups.append(sorted(descendants))
        self.bodies = np.array([b for group in groups for b in group], dtype=int)
        self.body_names = [name for name, group in zip(self.names, groups) for _ in group]
        self.ids = [np.flatnonzero(np.isin(m.geom_bodyid, group) &
                    ((m.geom_contype != 0) | (m.geom_conaffinity != 0))) for group in groups]
        if any(len(ids) == 0 for ids in self.ids):
            raise ValueError('Proximity guard has no compiled collision geometry')
        self.geoms = np.concatenate(self.ids) if self.ids else np.array([], dtype=int)
        self.starts = np.cumsum([0] + [len(ids) for ids in self.ids[:-1]])
        self.geom_owners = np.repeat(np.arange(len(self.names)), [len(ids) for ids in self.ids])
        self.body_owners = np.repeat(np.arange(len(self.names)), [len(group) for group in groups])
        self.geom_to_guard = dict(zip(map(int, self.geoms), self.geom_owners))
        if any(int(g) in self.geom_to_guard for g in np.r_[m.pair_geom1, m.pair_geom2]):
            raise ValueError('Explicit contact pairs bypass proximity masks; remove the guard pair first')
        self.types = m.geom_contype[self.geoms].copy()
        self.affinity = m.geom_conaffinity[self.geoms].copy()
        self.body_types = m.body_contype[self.bodies].copy()
        self.body_affinity = m.body_conaffinity[self.bodies].copy()
        core = {m.body(n).id for n in self.config['core']}
        moving = set(core)
        for b in range(1, m.nbody):
            if m.body(b).name.startswith('g1_') or int(m.body_parentid[b]) in moving:
                moving.add(b)
        self.probes = np.array([g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in moving
                               and (m.geom_contype[g] or m.geom_conaffinity[g])], dtype=int)
        self.active = set()
        self.peak_total = len(core)
        self.reset()

    def _boxes(self, ids):
        m, d = self.model, self.data
        rotations = d.geom_xmat[ids].reshape(-1, 3, 3)
        centers = d.geom_xpos[ids] + np.einsum('nij,nj->ni', rotations, m.geom_aabb[ids, :3])
        extents = np.einsum('nij,nj->ni', np.abs(rotations), m.geom_aabb[ids, 3:])
        return centers - extents, centers + extents

    def reset(self):
        # Layout reset may change fixed poses. Rebuild bounds and masks, rather
        # than relying on the previous episode's selected guard set.
        self.guard_boxes = self._boxes(self.geoms)
        self.guard_group_boxes = ((np.minimum.reduceat(self.guard_boxes[0], self.starts),
                                   np.maximum.reduceat(self.guard_boxes[1], self.starts))
                                  if len(self.names) else self.guard_boxes)
        self.peak_total = len(self.config['core'])
        self.active = set()
        self.update()

    def set_active(self, names):
        selected = set(names)
        if not selected <= set(self.names):
            raise ValueError('Unknown proximity collision guard in render state')
        m = self.model
        selected_flags = np.array([n in selected for n in self.names], dtype=bool)
        enabled = selected_flags[self.geom_owners]
        m.geom_contype[self.geoms] = self.types * enabled
        m.geom_conaffinity[self.geoms] = self.affinity * enabled
        body_enabled = selected_flags[self.body_owners]
        m.body_contype[self.bodies] = self.body_types * body_enabled
        m.body_conaffinity[self.bodies] = self.body_affinity * body_enabled
        self.active = selected
        self.peak_total = max(self.peak_total, len(selected) + len(self.config['core']))

    def update(self):
        self.next_update = float(self.data.time) + self.config['update_interval_s']
        if not len(self.probes) or not len(self.geoms):
            self.set_active([])
            return
        # Anticipate fast movement across a step. A hard count cap must never
        # turn off collisions at the expense of hands passing through stock.
        import mujoco
        velocities = np.empty((len(self.probes), 6))
        for row, geom in enumerate(self.probes):
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_GEOM, int(geom), velocities[row], 0)
        speed = float(np.max(np.linalg.norm(velocities[:, 3:], axis=1) +
                             np.linalg.norm(velocities[:, :3], axis=1) * self.model.geom_rbound[self.probes]))
        lookahead = 2 * self.config['update_interval_s'] * speed
        safety = self.config['safety_m'] + lookahead
        # Reject distant *groups* with enclosing boxes before expanding every
        # guard geom against every probe geom. Their distances are lower bounds:
        # a rejected group cannot meet safety, activation or release thresholds.
        # Keep the original per-geom distance for all remaining groups, so both
        # imminent contacts and nearest-first budget selection stay unchanged.
        lo, hi = self._boxes(self.probes)
        a, b = self.guard_group_boxes
        gap = np.maximum(0., np.maximum(a[:, None, :] - hi[None, :, :],
                                      lo[None, :, :] - b[:, None, :]))
        lower_squared = np.min(np.einsum('npi,npi->np', gap, gap), axis=1)
        cutoff = max(safety, self.config['activate_m'], self.config['release_m'])
        distances = np.full(len(self.names), np.inf)
        # The broad-phase reduction may round differently from the exact sum.
        # Expand only its cutoff; the original fine-phase threshold stays exact.
        candidates = np.flatnonzero(lower_squared <= cutoff * cutoff * (1 + 32*np.finfo(float).eps))
        a, b = self.guard_boxes
        for index in candidates:
            start = self.starts[index]
            end = start + len(self.ids[index])
            gap = np.maximum(0., np.maximum(a[start:end, None, :] - hi[None, :, :],
                                          lo[None, :, :] - b[start:end, None, :]))
            distances[index] = np.sqrt(np.min(np.sum(gap * gap, axis=2)))
        selected = {n for n, dist in zip(self.names, distances) if dist <= safety}
        for contact in self.data.contact:
            if contact.efc_address >= 0:
                for geom in (contact.geom1, contact.geom2):
                    index = self.geom_to_guard.get(int(geom))
                    if index is not None:
                        selected.add(self.names[index])
        ranked = sorted(zip(distances, self.names))
        budget = max(0, self.config['preferred_total'] - len(self.config['core']))
        for dist, name in ranked:
            if len(selected) >= budget:
                break
            if dist <= (self.config['release_m'] if name in self.active else self.config['activate_m']):
                selected.add(name)
        self.set_active(selected)

    def before_step(self):
        # Physics and SONIC remain at their original rates. Only spatial
        # selection is amortized to 50 Hz, with a two-period swept margin.
        if float(self.data.time) + 1e-9 >= self.next_update:
            self.update()

    def diagnostics(self):
        return {'dynamic_props': self.config['core'], 'active_collision_guards': sorted(self.active),
                'active_total': len(self.config['core']) + len(self.active),
                'preferred_total': self.config['preferred_total'], 'peak_total': self.peak_total,
                'safety_budget_exceeded': len(self.config['core']) + len(self.active) > self.config['preferred_total']}
