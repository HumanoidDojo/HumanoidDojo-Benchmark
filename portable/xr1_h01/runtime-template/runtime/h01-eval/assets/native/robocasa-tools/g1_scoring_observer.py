"""Read-only candidate physical observations for the atlas's 40 tasks/131 phases.

No controller is created and no model, qpos, control or task goal is written.
Call start() after the final reset/randomization. capture_step() is optional but
recommended after every physics step; observe() throttles expensive geometry to
sample_hz. Thresholds are candidates, not calibrated benchmark specifications.
"""
from __future__ import annotations

import copy
import math
import time

import mujoco
import numpy as np


DEFAULT_THRESHOLDS = {
    'sample_hz': 20., 'hold_s': 1., 'grasp_hold_s': .15,
    'h03_transport_contact_gap_s': .08,
    'h03_pan_min_table_coverage': .90, 'h03_pan_min_table_load_fraction': .10,
    'contact_force_n': .05, 'lift_m': .04, 'linear_speed_mps': .08,
    'angular_speed_rps': .25, 'upright_cos': .92,
    'placement_xy_tol_m': .025, 'placement_z_tol_m': .04,
    'placement_above_m': .35, 'placement_approach_m': .35,
    'open_angle_rad': .65, 'pedal_open_angle_rad': .35,
    'open_handle_precontact_max_rad': .15,
    'pedal_closed_angle_rad': .12, 'handle_radius_m': .12,
    'waist_radius_m': .13, 'constraint_grace_s': .25,
    'push_goal_radius_m': .20, 'push_motion_m': .10,
    'door_cross_margin_m': .08, 'door_aperture_tol_m': .08,
    'fall_pelvis_m': .35, 'fall_up_cos': .65,
    'target_lost_below_floor_m': -.15, 'target_outside_margin_m': .50,
    'h03_drop_height_m': .12, 'h03_drop_hold_s': .20,
    'neighbour_topple_cos': .45, 'neighbour_drop_m': .20,
    'neighbour_confirm_s': .50, 'ink_remaining_fraction': .05,
    'neighbour_xy_margin_m': .60, 'neighbour_z_margin_m': .60,
    'magnetic_force_n': .10,
    'insertion_depth_m': .04, 'bottom_contact_tol_m': .025, 'pedal_reset_tol_rad': .04,
    'support_normal_z_min': .30,
    'auxiliary_support_load_fraction': .10,
    # None disables a boundary which requires task-specific calibration.
    'forbidden_contact_force_n': None, 'forbidden_contact_hold_s': .06,
}


def _rule(kind, obj=None, dest=None, **kw):
    return dict(kind=kind, object=obj, destination=dest, **kw)


def task_rules(task_id, objects):
    """Explicit atlas mapping. Indices refer to *current env.task* bindings."""
    o = objects
    def r(kind, i=0, j=None, **kw):
        return _rule(kind, o[i] if i is not None else None,
                     o[j] if j is not None else None, **kw)
    def move(i=0, j=1, mode='surface', hand='any'):
        return [r('acquire', i, hand=hand), r('above', i, j, mode=mode),
                r('place', i, j, mode=mode, retain=True)]
    if task_id == 'H01':
        return [r('contact', hand='both'), r('acquire', hand='both', vertical_lift=True),
                r('hold', hand='both', vertical_lift=True, retain=True)]
    if task_id in ('H02', 'O01', 'R01', 'R02', 'R06', 'I01', 'I02', 'I03'):
        return move(mode='inside')
    if task_id == 'H04':
        return [r('contact'), r('upright'), r('upright_release', retain=True)]
    if task_id in ('H05', 'H06', 'O08', 'R04'):
        return move()
    if task_id == 'H03':
        return [r('acquire', handle=True), r('above', 0, 1, handle=True, after=(0,)),
                r('place', 0, 1, retain=True)]
    if task_id == 'H07':
        return [r('door_contact'), r('door_open'), r('door_open', retain=True)]
    if task_id == 'H08':
        return [r('open'), r('acquire', 1, after=(0,)), r('above', 1, 2, mode='inside'),
                r('place', 1, 2, mode='inside', retain=True)]
    if task_id == 'H09':
        return [r('place', 0, 1, mode='inside', retain=True),
                r('acquire', 1, hand='both', contents=o[:1], after=(0,)),
                r('above', 1, 2, contents=o[:1], after=(1,)),
                r('place', 1, 2, contents=o[:1], retain=True)]
    if task_id == 'H10':
        return [r('acquire'), r('pedal', 3, lid=o[2]),
                r('place', 0, 1, mode='inside', lid=o[2], foot_required=True, retain=True),
                r('pedal_release', 3, lid=o[2], retain=True)]
    if task_id == 'O02':
        # Picking up the marker is the whole task; no pen-cup destination or
        # release phase. Retain real contact and vertical clearance until finish.
        return [r('acquire', vertical_lift=True, retain=True)]
    if task_id == 'O03':
        return [r('acquire'), r('board_contact', 0, 1), r('magnet', 0, 1, retain=True)]
    if task_id == 'O04':
        return [r('contact'), r('above', 0, 1), r('place', 0, 1, retain=True)]
    if task_id == 'O05':
        return [r('acquire', hand='both'),
                r('above', 0, 1, mode='surface', hand='both'),
                r('place', 0, 1, mode='surface', retain=True)]
    if task_id == 'O06':
        return [r('push_contact'), r('push_enter', 0, 2), r('park', 0, 2, retain=True)]
    if task_id == 'O07':
        return [r('open_any', 0, doors=o[:2]), r('acquire', 2, single_vertical=True, after=(0,)),
                r('hold', 2, single_vertical=True, retain=True)]
    if task_id == 'O09':
        return [r('open_any', 0, doors=o[:2]), r('acquire', 2, single_vertical=True, after=(0,)),
                r('above', 2, 3), r('place', 2, 3, retain=True)]
    if task_id == 'O10':
        return [r('acquire'), r('board_contact', 0, 1), r('wipe', 0, 1, retain=True)]
    if task_id in ('R03', 'R08'):
        return [r('handle'), r('acquire', handle=True, vertical_lift=True),
                r('hold', handle=True, vertical_lift=True, retain=True)]
    if task_id == 'R05':
        return [r('acquire'), r('near', 0, 1), r('above', 0, 1), r('place', 0, 1, retain=True)]
    if task_id == 'R07':
        return [r('open'), r('acquire', 1, after=(0,)), r('above', 1, 2), r('place', 1, 2, retain=True)]
    if task_id == 'R09':
        return [r('handle'), r('acquire', handle=True, vertical_lift=True), r('above', 0, 1), r('place', 0, 1, retain=True)]
    if task_id == 'R10':
        return [r('acquire', 1), r('place', 1, 3, retain=True),
                r('acquire', 2), r('place', 2, 3, retain=True)]
    if task_id in ('I04', 'I07'):
        return move(hand='both')
    if task_id == 'I05':
        return [r('acquire', hand='both'), r('near', 0, 1), r('above', 0, 1),
                r('place', 0, 1, retain=True)]
    if task_id == 'I06':
        return [r('open'), r('cross'), r('cross_stable', retain=True)]
    if task_id == 'I08':
        return [r('push_contact'), r('push_enter'), r('park', retain=True)]
    if task_id == 'I09':
        return [*[r('place', i, 3, mode='inside', retain=True) for i in range(3)],
                r('place', 3, 4, mode='upper', contents=o[:3], retain=True),
                r('push_enter', 4, contents=o[:3], cargo=(o[3], o[4], 'upper')),
                r('park', 4, contents=o[:3], cargo=(o[3], o[4], 'upper'), retain=True)]
    if task_id == 'I10':
        return [r('acquire', hand='both'), r('place', 0, 1, retain=True),
                r('push_enter', 1, cargo=(o[0], o[1], 'surface')),
                r('park', 1, cargo=(o[0], o[1], 'surface'), retain=True)]
    raise ValueError(f'No scoring observation mapping for {task_id}')


PHASE_COUNTS = {
    'H01': 3, 'H02': 3, 'H03': 3, 'H04': 3, 'H05': 3, 'H06': 3,
    'H07': 3, 'H08': 4, 'H09': 4, 'H10': 4,
    'O01': 3, 'O02': 1, 'O03': 3, 'O04': 3, 'O05': 3, 'O06': 3,
    'O07': 3, 'O08': 3, 'O09': 4, 'O10': 3,
    'R01': 3, 'R02': 3, 'R03': 3, 'R04': 3, 'R05': 4, 'R06': 3,
    'R07': 4, 'R08': 3, 'R09': 4, 'R10': 4,
    'I01': 3, 'I02': 3, 'I03': 3, 'I04': 3, 'I05': 4, 'I06': 3,
    'I07': 3, 'I08': 3, 'I09': 6, 'I10': 4,
}
assert len(PHASE_COUNTS) == 40 and sum(PHASE_COUNTS.values()) == 131


class SceneScoringObserver:
    def __init__(self, env, thresholds=None):
        self.env, self.m, self.d = env, env.model, env.data
        self.thresholds = dict(DEFAULT_THRESHOLDS)
        if thresholds is None:
            from g1_task_scoring import load_thresholds
            thresholds = load_thresholds(task_id=(env.task or {}).get('id'))
        if thresholds:
            self.thresholds.update(thresholds.get('values', thresholds))
        for key, value in self.thresholds.items():
            if value is not None and (not isinstance(value, (float, int)) or not math.isfinite(value)
                                      or (value < 0 and key != 'target_lost_below_floor_m')):
                raise ValueError(f'Invalid candidate scoring threshold {key}: {value}')
        if self.thresholds['sample_hz'] <= 0:
            raise ValueError('sample_hz must be positive')
        self.started = False
        self._rubric = {}
        # The scorer owns the portable atlas copy. An absent copy never makes a
        # physics measurement unavailable: the observer has its own explicit IDs.
        try:
            from g1_task_scoring import load_rubric
            rubric = load_rubric()
            self._rubric = {p['id']: p for t in rubric['tasks'] for p in t['phases']}
        except (ImportError, AttributeError, FileNotFoundError):
            pass
        for pid, description in env.task.get('scoring_phase_descriptions', {}).items():
            self._rubric[pid] = {**self._rubric.get(pid, {}), **description}

    def _cache_contact_metadata(self):
        """Cache model-owned identities; each reset rebuilds this table."""
        body_names = [self.m.body(b).name for b in range(self.m.nbody)]
        self._contact_geoms = []
        for gid, bid in enumerate(self.m.geom_bodyid):
            name = body_names[int(bid)]
            group = int(self.geom_groups[gid])
            object_id = self.names[group] if group >= 0 else name if name in self.names else None
            robot = name.startswith('g1_')
            side = next((hand for hand in ('left', 'right')
                         if name.startswith('g1_' + hand + '_')), None)
            arm = any(part in name for part in ('hand', 'wrist', 'elbow', 'shoulder'))
            hand = 'hand' in name or 'wrist' in name
            foot = 'ankle' in name or 'foot' in name
            self._contact_geoms.append((int(bid), name, object_id, robot, side, arm, hand, foot))

    def _missing(self, code, message, *, required=True, phase_id=None):
        row = dict(code=code, message=message, required=required)
        if phase_id is not None:
            row['phase_id'] = phase_id
        self.unavailable[code] = row

    def _fatal(self, code, message, evidence):
        if code not in self.events:
            self.events[code] = dict(code=code, message=message, evidence=copy.deepcopy(evidence),
                                     sim_time=float(self.d.time))

    def start(self):
        """Register the actual randomized state; does not advance simulation."""
        from humanoidbench.execution.geometry import Geometry
        from humanoidbench.execution.evaluator import Evaluator
        self.m, self.d = self.env.model, self.env.data
        self.task = copy.deepcopy(self.env.task or {})
        self.task_id = self.task.get('id', '')
        self.objects = list(self.task.get('objects', []))
        self.rules = task_rules(self.task_id, self.objects)
        if len(self.rules) != PHASE_COUNTS[self.task_id]:
            raise ValueError('Atlas phase mapping count mismatch')
        self.geometry = Geometry(self.env)
        self.evaluator = Evaluator(self.env, self.geometry)
        self.unavailable, self.events, self.initial = {}, {}, {}
        self._bounds_cache, self._state_cache = {}, {}
        self.groups, self.body_groups = {}, {}
        self.geom_groups = np.full(self.m.ngeom + 1, -1, dtype=np.int32)
        self.names = list(dict.fromkeys(self.objects))
        self._ids = {name: i for i, name in enumerate(self.names)}
        self._joint_initial = {}
        self._handle_sites = {}
        self._long_axes = {}
        self._long_half_lengths = {}
        self._placement_footprints = {}
        for name in self.names:
            try:
                bid = self.m.body(name).id
                desc = {bid}
                for b in range(bid + 1, self.m.nbody):
                    if int(self.m.body_parentid[b]) in desc:
                        desc.add(b)
                self.groups[name] = desc
                # Preserve the most specific child group, e.g. pedal vs trash.
                for b in desc:
                    previous = self.body_groups.get(b)
                    if previous is None or len(desc) < len(self.groups[previous]):
                        self.body_groups[b] = name
                lo, hi = self.geometry.bounds(name)
                center = (lo + hi) / 2
                self.initial[name] = dict(bottom=float(lo[2]), center=center,
                                          rotation=self.d.xmat[bid].reshape(3, 3).copy(),
                                          body_pos=self.d.xpos[bid].copy(),
                                          com=self.d.xipos[bid].copy())
                self._joint_initial[name] = self._joint(name)
                local_extents = np.zeros(3)
                for g in self.geometry.ids(name):
                    local_rotation = self.initial[name]['rotation'].T @ self.d.geom_xmat[g].reshape(3, 3)
                    local_extents = np.maximum(local_extents, np.abs(local_rotation) @ self.m.geom_size[g])
                self._long_axes[name] = int(np.argmax(local_extents))
                self._long_half_lengths[name] = float(local_extents.max())
                if self.task_id == 'H03' and name == 'H_frying_pan':
                    # The pan sits on its circular base; its handle may extend
                    # beyond the table. Identify the authored base by shape,
                    # not generated geom numbers, which change on re-export.
                    disks = [g for g in self.geometry.ids(name)
                             if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER
                             and self.m.geom_bodyid[g] == bid
                             and self.m.geom_size[g, 0] > 3*self.m.geom_size[g, 1]
                             and np.linalg.norm(self.m.geom_pos[g, :2]) <= .25*self.m.geom_size[g, 0]
                             and abs(self.m.geom_pos[g, 2]-self.m.geom_size[g, 1]) <= .01
                             and abs((self.initial[name]['rotation'].T
                                      @ self.d.geom_xmat[g].reshape(3, 3))[2, 2]) > .95]
                    if disks:
                        self._placement_footprints[name] = max(disks, key=lambda g: self.m.geom_size[g, 0])
                catalog_row = next((r for cat in ('openable', 'movable') for r in self.env.catalog.get(cat, [])
                                    if r.get('id') == name), {})
                site_name = catalog_row.get('handle_site', catalog_row.get('grasp_site', name + '_grasp'))
                folding = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, name + '_folding_handle_grasp')
                site = folding if folding >= 0 else mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, site_name)
                if site < 0:
                    sites = [s for s in range(self.m.nsite) if int(self.m.site_bodyid[s]) in desc
                             and 'handle' in self.m.site(s).name.lower()]
                    site = sites[0] if len(sites) == 1 else -1
                self._handle_sites[name] = site
            except (ValueError, KeyError) as exc:
                self._missing('object:' + name, f'目标或碰撞几何不可测：{name}: {exc}')
        for g, b in enumerate(self.m.geom_bodyid):
            if int(b) in self.body_groups:
                self.geom_groups[g] = self._ids[self.body_groups[int(b)]]
        self.robot_bodies = [b for b in range(self.m.nbody) if self.m.body(b).name.startswith('g1_')]
        self.robot_geoms = np.array([g for g in range(self.m.ngeom)
                                    if int(self.m.geom_bodyid[g]) in self.robot_bodies
                                    and (self.m.geom_contype[g] or self.m.geom_conaffinity[g])], dtype=int)
        self.robot_geom_mask = np.r_[np.isin(self.m.geom_bodyid, self.robot_bodies), False]
        # Ownership and body-name classification are fixed for this model/reset.
        # Reusing Python tuples avoids named MuJoCo lookups and NumPy scalar
        # indexing for every solved contact on every 500-Hz physical step.
        self._cache_contact_metadata()
        self.pelvis = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, 'g1_pelvis')
        if self.pelvis < 0:
            self._missing('robot', '缺少 G1 骨盆，身体稳定与全身动作不可测')
        self._neighbors = []
        self._neighbor_bindings = []
        if self.task_id in ('O04', 'I07', 'I10') and self.objects[0] in self.initial:
            target_lo, target_hi = self.geometry.bounds(self.objects[0])
            asset = 'file_box' if self.task_id == 'O04' else 'carton'
            for row in self.env.catalog.get('movable', []):
                name = row.get('body', row.get('id'))
                if row.get('asset') != asset or name in self.names:
                    continue
                b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, name)
                if b < 0 or np.linalg.norm(self.d.xpos[b, :2]-self.initial[self.objects[0]]['center'][:2]) > 2.5:
                    continue
                collision_ids = self.geometry.ids(name)
                if collision_ids:
                    lo, hi = self.geometry.bounds(name)
                else:
                    # Locate inactive authored neighbors too. Their absence of
                    # dynamics is reported, rather than silently omitting them.
                    desc = {b}
                    for child in range(b+1, self.m.nbody):
                        if int(self.m.body_parentid[child]) in desc:
                            desc.add(child)
                    gids = [g for body in desc for g in range(self.m.body_geomadr[body], self.m.body_geomadr[body]+self.m.body_geomnum[body])]
                    if not gids:
                        continue
                    boxes = [self.geometry.geom_bounds(g) for g in gids]
                    lo, hi = np.min([x[0] for x in boxes], axis=0), np.max([x[1] for x in boxes], axis=0)
                gap = np.maximum(0., np.maximum(target_lo-hi, lo-target_hi))
                if np.linalg.norm(gap[:2]) > self.thresholds['neighbour_xy_margin_m'] or gap[2] > self.thresholds['neighbour_z_margin_m']:
                    continue
                j = int(self.m.body_jntadr[b])
                dynamic = bool(j >= 0 and self.m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and collision_ids)
                self._neighbor_bindings.append(dict(object=name, asset=asset, dynamic=dynamic,
                                                    collision_geom_count=len(collision_ids), bounds=[lo.tolist(), hi.tolist()],
                                                    initial_gap_xy_m=float(np.linalg.norm(gap[:2])), initial_gap_z_m=float(gap[2])))
                if dynamic:
                    self._neighbors.append((b, float(self.d.xpos[b, 2]), self.d.xmat[b].reshape(3, 3)[:, 2].copy(), 0.))
                else:
                    self._missing('non_target_neighbor:' + name, f'原操作区邻物 {name} 未保留可运动碰撞状态，不能评测其倾覆')
            if not self._neighbor_bindings:
                self._missing('non_target_neighbors', f'未找到原操作区的 {asset} 邻物绑定，不能评测禁止性倾覆')
        self._file_source_bounds = None
        self._file_extracted = False
        if self.task_id in ('O07', 'O09'):
            source = int(self.m.body_parentid[self.m.body(self.objects[0]).id])
            try:
                self._file_source_bounds = self.geometry.bounds(self.m.body(source).name)
            except ValueError:
                self._missing('file_extraction', '文件柜内部碰撞边界不可测，不能确认完整退出')
        self._frozen_regions, self._region_provenance = {}, {}
        if self.task_id == 'O04':
            destination = self.objects[1]
            authored = self.task.get('goals', {}).get('placement', {}).get(destination)
            if not authored:
                # O02 includes the monitor base and keyboard in the desk body.
                # The generic height-nearest surface selects the monitor base,
                # which cannot contain the file box. Use the largest horizontal
                # collision plate belonging to the specified desk instead.
                tops = [g for g in self.geometry.ids(destination)
                        if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
                        and self.m.geom_size[g, 2] < .09
                        and min(self.m.geom_size[g, :2]) > .08
                        and abs(self.d.geom_xmat[g].reshape(3, 3)[2, 2]) > .99]
                if tops:
                    top = max(tops, key=lambda g: np.prod(self.m.geom_size[g, :2]))
                    a, b = self.geometry.geom_bounds(top)
                    lo = np.array([a[0]+.02, a[1]+.02, b[2]])
                    hi = np.array([b[0]-.02, b[1]-.02, b[2]+.6])
                    self._frozen_regions[(destination, 'surface')] = (lo, hi)
                    self._region_provenance[destination] = dict(
                        mode='surface', bounds=[lo.tolist(), hi.tolist()],
                        region_source='O04 largest horizontal desk collision plate, candidate',
                        tabletop_geom=self.m.geom(top).name, calibrated=False,
                        frozen_at_reset=True)
                else:
                    self._missing('destination_tabletop', 'O04 指定办公桌缺少可识别的水平桌面碰撞板')
        if self.task_id == 'O05':
            destination = self.objects[1]
            authored = self.task.get('goals', {}).get('placement', {}).get(destination)
            if authored:
                lo, hi = self.geometry.region(destination, 'surface')
                self._frozen_regions[(destination, 'surface')] = (lo.copy(), hi.copy())
                self._region_provenance[destination] = dict(
                    mode='surface', bounds=[lo.tolist(), hi.tolist()],
                    region_source='authored three-chair meeting-table tabletop',
                    support_geom=authored.get('support_geom'),
                    frozen_at_reset=True, calibrated=False)
            else:
                self._missing('destination_tabletop', 'O05 缺少三把椅子旁会议桌的明确桌面目标区域')
        if self.task_id == 'O06':
            destination = self.objects[2]
            lo, hi = self.geometry.region(destination, 'beside')
            self._frozen_regions[(destination, 'beside')] = (lo.copy(), hi.copy())
            self._region_provenance[destination] = dict(mode='beside', bounds=[lo.tolist(), hi.tolist()],
                region_source='existing Geometry.region beside heuristic, candidate', calibrated=False,
                frozen_at_reset=True)
        self._door = None
        if self.task_id == 'I06' and self.objects[0] in self.initial and self.pelvis >= 0:
            name = self.objects[0]
            lo, hi = self.geometry.bounds(name)
            center = (lo + hi) / 2
            # Closed door's thinnest horizontal world axis defines the plane.
            axis = int(np.argmin((hi - lo)[:2]))
            normal = np.eye(3)[axis]
            if (center - self.d.xpos[self.pelvis]) @ normal < 0:
                normal = -normal
            tangent = np.array([-normal[1], normal[0], 0.])
            self._door = dict(center=center, normal=normal, tangent=tangent,
                              width=float(np.abs(tangent) @ (hi - lo)), height=float(hi[2] - lo[2]))
        self._seen = {name: dict(sides=set(), handles=set(), foot=False, acquired=False,
                                handle_seen=False, hand_contact_seen=False,
                                handle_first_delta=None, max_lift=0.) for name in self.names}
        self._durations, self._completed, self._current_holds, self._terminal_durations = {}, {}, {}, {}
        self._phase_contact_gaps = {}
        self._constraint_duration = {}
        self._chosen_hand = None
        self.constraints_ok = True
        self._ink_weights = None
        self._severe_collision_s = 0.
        self._largest_collision = None
        self._capture_calls = 0
        self._max_capture_dt = 0.
        self.constraint_evidence = {}
        if self._neighbor_bindings:
            self.constraint_evidence['non_target_neighbors'] = copy.deepcopy(self._neighbor_bindings)
        if 'no_box_handles' in self.task.get('constraints', []):
            target = self.objects[0]
            authored = next((r for r in self.env.catalog.get('movable', []) if r.get('id') == target), {})
            handles = [self.m.body(b).name for b in self.groups.get(target, ())
                       if 'handle' in self.m.body(b).name.lower()]
            if authored.get('handle_site') or handles:
                self._missing('no_box_handles', '资产存在把手，但缺少可区分把手与箱面的碰撞分区')
            elif authored.get('asset') == 'carton':
                self.constraint_evidence['no_box_handles'] = dict(authored_asset='carton', authored_handle_site=None,
                                                                physical_handle_bodies=[], measurable='no handle present in task asset')
            else:
                self._missing('no_box_handles', '未能确认目标箱资产无把手，也没有可区分把手的物理分区')
        if self.thresholds['forbidden_contact_force_n'] is None:
            self._missing('severe_collision_calibration', '禁止性严重碰撞力边界尚未标定；保留接触证据', required=False)
        self._foot_open_seen = False
        self._system_error = None
        self._numerical_warnings = {}
        for name in ('mjWARN_BADQPOS', 'mjWARN_BADQVEL', 'mjWARN_BADQACC', 'mjWARN_INERTIA'):
            index = getattr(mujoco.mjtWarning, name, None)
            if index is not None:
                self._numerical_warnings[name] = (int(index), int(self.d.warning[int(index)].number))
        self._contact_snapshot = {}
        self._quality_contacts = []
        self._quality_contact_dt = 0.
        self._initial_supports = {name: set() for name in self.names}
        self._initial_support_heights = {name: {} for name in self.names}
        self._h03_drop_s = 0.
        from humanoidbench.deformable import contact_names
        for contact in self.d.contact:
            if contact.dist > .005:
                continue
            contact_bodies = contact_names(self.m, contact)
            for side, gid in enumerate((contact.geom1, contact.geom2)):
                group = int(self.geom_groups[gid])
                other_gid = (contact.geom2, contact.geom1)[side]
                if group >= 0 and other_gid >= 0 and not contact_bodies[1-side].startswith('g1_'):
                    normal_z = (-1 if side == 0 else 1)*float(contact.frame[2])
                    if normal_z >= self.thresholds['support_normal_z_min']:
                        name = self.names[group]
                        body = int(self.m.geom_bodyid[other_gid])
                        self._initial_supports[name].add(body)
                        heights = self._initial_support_heights[name]
                        heights[body] = max(heights.get(body, -math.inf), float(contact.pos[2]))
        if self.task_id == 'H04' and not self._initial_supports[self.objects[0]]:
            self._missing('original_support', 'H04 初始瓶体未与可识别原操作面建立接触，无法确认原面落稳')
        self._last_capture = self._last_observe = self._last_geometry = None
        self._last_output = None
        self._start_time = float(self.d.time)
        self._previous_positions = {}
        self._robot_path = self._object_path = 0.
        self._last_robot = self.d.xpos[self.pelvis].copy() if self.pelvis >= 0 else None
        self.started = True
        return self

    def _joint(self, name):
        b = self.m.body(name).id
        j = int(self.m.body_jntadr[b])
        if j < 0 or self.m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            return None
        return float(self.d.qpos[self.m.jnt_qposadr[j]])

    def _bounds(self, name):
        if name not in self._bounds_cache:
            self._bounds_cache[name] = self.geometry.bounds(name)
        return self._bounds_cache[name]

    def _contacts(self):
        self._largest_collision = None
        self._quality_contacts = []
        if not hasattr(self, '_contact_geoms'):
            self._cache_contact_metadata()
        result = {name: dict(sides=set(), hands=set(), handles=set(), waist=set(),
                             others=set(), contact_bodies=set(), upward_load_bodies=set(), support_bodies=set(), foot=False,
                             side_upward_load_n={'left': 0., 'right': 0.},
                             normal_force_n=0., contact_points=[], support_contacts=[]) for name in self.names}
        if not len(self.d.contact):
            return result
        cgs = self.d.contact.geom
        selected = np.flatnonzero((self.d.contact.efc_address >= 0)
                                  & ((self.geom_groups[cgs] >= 0).any(axis=1)
                                     | self.robot_geom_mask[cgs].any(axis=1)
                                     | (cgs < 0).any(axis=1)))
        # Decode just the normal force in bulk before querying full wrenches.
        # Elliptic contacts store it directly; pyramidal contacts sum their
        # nonnegative edge forces. Keep a small tolerance at the cutoff.
        if len(selected):
            addresses = self.d.contact.efc_address[selected]
            normal = self.d.efc_force[addresses].copy()
            if self.m.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL:
                widths = np.maximum(1, 2*(self.d.contact.dim[selected]-1))
                prefix = np.r_[0., np.cumsum(self.d.efc_force)]
                normal = prefix[addresses+widths]-prefix[addresses]
            # Keep weak solved contacts for aggregate environment support.
            selected = selected[np.abs(normal) > 1e-10]
        from humanoidbench.deformable import contact_names
        # Query the solved wrench exactly once per contact, then rotate all
        # vectors together instead of dispatching a tiny NumPy product for
        # each of the many weak support points on tessellated objects.
        wrenches = np.empty((len(selected), 6))
        for row, ci in enumerate(selected):
            mujoco.mj_contactForce(self.m, self.d, int(ci), wrenches[row])
        frames = self.d.contact.frame[selected].reshape(-1, 3, 3)
        worlds = (frames.transpose(0, 2, 1) @ wrenches[:, :3, None])[:, :, 0]
        support_candidates = {name: {} for name in self.names}
        geoms = self._contact_geoms
        for row, ci in enumerate(selected):
            c = self.d.contact[int(ci)]
            gids = (int(c.geom1), int(c.geom2))
            if min(gids) >= 0:
                metadata = (geoms[gids[0]], geoms[gids[1]])
                names = (metadata[0][1], metadata[1][1])
            else:
                # Flex contact ownership depends on contact.flex, not geom -1.
                names = contact_names(self.m, c)
                metadata = tuple(geoms[gid] if gid >= 0 else
                    (-1, name, name if name in result else None, False, None, False, False, False)
                    for gid, name in zip(gids, names))
            force = abs(float(wrenches[row, 0]))
            # A tessellated bowl spreads its weight over many weak contacts.
            # Accumulate environment support before the per-contact threshold
            # used for hand contacts, collision events and quality sampling.
            world = worlds[row]
            for side in (0, 1):
                name = metadata[side][2]
                other_meta = metadata[1-side]
                if name is None or gids[1-side] < 0 or other_meta[3]:
                    continue
                other_body = other_meta[0]
                if other_body in self.groups[name]:
                    continue
                sign = -1 if side == 0 else 1
                applied = sign * world
                if applied[2] > 1e-10:
                    support_contact = dict(
                        body_id=other_body, body=names[1-side], position=c.pos.tolist(),
                        normal_force_n=force, force_on_object_world_n=applied.tolist(),
                        normal_on_object_z=sign*float(c.frame[2]))
                    if self.task_id == 'O05':
                        # Distinguish the authored tabletop from other shapes
                        # on the same table body when partial overhang is legal.
                        support_contact['support_geom_id'] = gids[1-side]
                    support_candidates[name].setdefault(other_body, []).append(support_contact)
            if force < self.thresholds['contact_force_n']:
                continue
            # Reuse the same solved wrench for quality sampling. No second
            # contact-force query or geometry pass is needed at 100 Hz.
            self._quality_contacts.append(dict(
                contact_index=int(ci), geom_ids=list(gids),
                body_names=list(names),
                body_ids=[metadata[0][0], metadata[1][0]],
                object_ids=[metadata[0][2], metadata[1][2]],
                position=c.pos.tolist(), normal_world=c.frame[:3].tolist(),
                force_on_second_world_n=world.tolist(), normal_force_n=force))
            if metadata[0][3] != metadata[1][3]:
                robot_index = 0 if metadata[0][3] else 1
                robot_name, foreign_name = names[robot_index], names[1-robot_index]
                foot_floor = metadata[robot_index][7] and c.pos[2] < .12
                intentional_arm = (self.geom_groups[gids[1-robot_index]] >= 0
                                   and metadata[robot_index][5])
                if not foot_floor and not intentional_arm and (self._largest_collision is None or force > self._largest_collision['normal_force_n']):
                    self._largest_collision = dict(robot_body=robot_name, other_body=foreign_name,
                                                   normal_force_n=force, position=c.pos.tolist())
            for side in (0, 1):
                name = metadata[side][2]
                if name is None:
                    continue
                other_meta = metadata[1-side]
                other = other_meta[1]
                row = result[name]
                row['others'].add(other)
                row['normal_force_n'] += force
                if not other_meta[3]:
                    if gids[1-side] >= 0:
                        other_body = other_meta[0]
                        row['contact_bodies'].add(other_body)
                    continue
                if other_meta[7]:
                    row['foot'] = True
                hand = other_meta[4]
                if hand is not None and other_meta[5]:
                    row['sides'].add(hand)
                    force_on_object = (-1 if side == 0 else 1)*world
                    row['side_upward_load_n'][hand] += max(0., float(force_on_object[2]))
                    if other_meta[6]:
                        row['hands'].add(hand)
                    site = self._handle_sites.get(name, -1)
                    point = self.d.site_xpos[site] if site >= 0 else None
                    distance = float(np.linalg.norm(c.pos - point)) if point is not None else None
                    handle_radius = self.thresholds['handle_radius_m']
                    if self.task_id == 'H08' and name == self.objects[0]:
                        # The DEX3 palm/wrist can contact the panel behind the handle
                        # while fingers wrap it. Include that near-handle contact band.
                        handle_radius = max(handle_radius, .18)
                    if distance is not None and distance <= handle_radius:
                        row['handles'].add(hand)
                    if distance is not None and distance <= self.thresholds['waist_radius_m']:
                        row['waist'].add(hand)
                    row['contact_points'].append(dict(side=hand, body=other,
                                                     position=c.pos.tolist(), grasp_distance_m=distance))
        for name, by_body in support_candidates.items():
            row = result[name]
            for body_id, points in by_body.items():
                load = sum(p['force_on_object_world_n'][2] for p in points)
                if load < self.thresholds['contact_force_n']:
                    continue
                row['upward_load_bodies'].add(body_id)
                row['contact_bodies'].add(body_id)
                supporting = [p for p in points if p['normal_on_object_z'] >= self.thresholds['support_normal_z_min']]
                if sum(p['force_on_object_world_n'][2] for p in supporting) >= self.thresholds['contact_force_n']:
                    row['support_bodies'].add(body_id)
                row['support_contacts'].extend(points)
        return result

    def _load_bearing_sides(self, name, contact):
        mass = float(self.m.body_subtreemass[self.m.body(name).id])
        threshold = max(self.thresholds['contact_force_n'], mass*np.linalg.norm(self.m.opt.gravity)*self.thresholds['auxiliary_support_load_fraction'])
        return {side for side, force in contact['side_upward_load_n'].items() if force >= threshold}

    def _h03_drop(self, contacts, dt):
        """Confirm a released bottle supported below its original work surface.

        A sink rim and its basin can belong to the same body, so identity alone
        cannot distinguish returning to the counter from falling into the sink.
        Use solved bottom-support heights and COM, with no geometry scan per step.
        This failure boundary is specific to H04, not other placement tasks.
        """
        if self.task_id != 'H04':
            return
        name = self.objects[0]
        heights = self._initial_support_heights.get(name, {})
        if not heights or name not in self.initial:
            return
        contact = contacts[name]
        original_height = max(heights.values())
        boundary = self.thresholds['h03_drop_height_m']
        bid = self.m.body(name).id
        drop = float(self.initial[name]['com'][2] - self.d.xipos[bid, 2])
        lower = [point for point in contact['support_contacts']
                 if point['normal_on_object_z'] >= self.thresholds['support_normal_z_min']
                 and original_height - point['position'][2] >= boundary]
        load = sum(point['force_on_object_world_n'][2] for point in lower)
        # Rotation can raise the COM of an upright bottle inside a lower basin.
        # Its upward support contact also measures the actual supported bottom;
        # use either drop, without rebuilding geometry bounds at physics cadence.
        bottom_drop = (self.initial[name]['bottom'] - min(p['position'][2] for p in lower)
                       if lower else 0.)
        hand_sides = self._load_bearing_sides(name, contact)
        active = (max(drop, bottom_drop) >= boundary and load >= self.thresholds['contact_force_n']
                  and not contact['hands'] and not hand_sides)
        self._h03_drop_s = self._h03_drop_s + dt if active else 0.
        if active and self._h03_drop_s >= self.thresholds['h03_drop_hold_s']:
            self._fatal('object_dropped:' + name, '指定瓶体掉离原操作面并由较低环境表面承载',
                        dict(object=name, com_drop_m=drop, supported_bottom_drop_m=bottom_drop,
                             original_support_height_m=original_height,
                             lower_support_contacts=lower, lower_support_load_n=load,
                             hand_contact_sides=sorted(contact['hands']),
                             load_bearing_hands=sorted(hand_sides), sustained_s=self._h03_drop_s,
                             required_drop_m=boundary,
                             required_hold_s=self.thresholds['h03_drop_hold_s']))

    def _violation(self, key, active, dt, message, evidence):
        self._constraint_duration[key] = self._constraint_duration.get(key, 0.) + dt if active else 0.
        if self._constraint_duration[key] >= self.thresholds['constraint_grace_s']:
            self.constraints_ok = False
            self._fatal('constraint:' + key, message, evidence)

    def capture_step(self):
        """Accumulate brief contact/constraint events at actual physics cadence.

        Geometry bounds and phase predicates are deliberately not scanned here.
        Calling only observe() remains supported, but then transient evidence is
        limited to sample_hz; the result explicitly reports capture cadence.
        """
        if not self.started:
            self.start()
        now = float(self.d.time)
        if not math.isfinite(now) or not all(np.isfinite(a).all() for a in (self.d.qpos, self.d.qvel, self.d.ctrl)):
            self._missing('nonfinite_state', '物理状态非有限，后续几何测量不可用')
            self._system_error = dict(code='nonfinite_state', message='MuJoCo 状态出现非有限值')
            return
        new_warnings = [name for name, (i, count) in self._numerical_warnings.items()
                        if self.d.warning[i].number > count]
        if new_warnings:
            self._missing('numerical_warning', 'MuJoCo 报告新数值异常，执行状态不再可信')
            self._system_error = dict(code='numerical_warning', message='MuJoCo 数值状态异常', warnings=new_warnings)
            return
        if self._last_capture is not None and now == self._last_capture:
            return
        dt = max(0., now - self._last_capture) if self._last_capture is not None else 0.
        self._quality_contact_dt = (dt if self._last_capture is not None
                                    else max(0., now-self._start_time))
        self._last_capture = now
        self._capture_calls += 1
        self._max_capture_dt = max(self._max_capture_dt, dt)
        if self.pelvis >= 0:
            height = float(self.d.xpos[self.pelvis, 2])
            up = float(self.d.xmat[self.pelvis, 8])
            if height < self.thresholds['fall_pelvis_m'] or up < self.thresholds['fall_up_cos']:
                self._fatal('fall', '机器人失去平衡', dict(pelvis_height_m=height, pelvis_up_cos=up))
        contacts = self._contacts()
        self._contact_snapshot = contacts
        self._h03_drop(contacts, dt)
        threshold = self.thresholds['forbidden_contact_force_n']
        collision = self._largest_collision
        self._severe_collision_s = (self._severe_collision_s + dt if threshold is not None and collision is not None
                                   and collision['normal_force_n'] >= threshold else 0.)
        if self._severe_collision_s >= self.thresholds['forbidden_contact_hold_s']:
            self._fatal('prohibited_collision', '非操作部位与环境发生超过已配置边界的持续严重碰撞',
                        dict(**collision, sustained_s=self._severe_collision_s))
        for name, c in contacts.items():
            seen = self._seen[name]
            seen['sides'].update(c['sides'])
            seen['handles'].update(c['handles'])
            seen['foot'] |= c['foot']
            seen['handle_seen'] |= bool(c['handles'])
            seen['hand_contact_seen'] |= bool(c['hands'])
            if c['handles'] and seen['handle_first_delta'] is None and self._joint_initial.get(name) is not None:
                seen['handle_first_delta'] = abs(self._joint(name) - self._joint_initial[name])
        if self.task_id in ('O07', 'O09'):
            name = self.objects[2]
            c = contacts[name]
            airborne = not c['upward_load_bodies'] and bool(c['sides'])
            bearing = self._load_bearing_sides(name, c)
            if airborne and self._chosen_hand is None:
                if len(bearing) == 1:
                    self._chosen_hand = next(iter(bearing))
                elif len(c['hands']) == 1:
                    self._chosen_hand = next(iter(c['hands']))
            extracting = self.task_id == 'O07' or not self._file_extracted
            bad = extracting and airborne and (len(bearing) > 1 or bool(bearing - {self._chosen_hand}) or not self._long_vertical(name))
            self._violation('single_hand_vertical_file', bad, dt, '文件盒未保持同一单手控制',
                            dict(object=name, contact_sides=sorted(c['sides']), load_bearing_sides=sorted(bearing),
                                 side_upward_load_n=c['side_upward_load_n'], chosen_hand=self._chosen_hand))
        if self.task_id in ('I04', 'I05', 'I07', 'I10'):
            name = self.objects[0]
            c = contacts[name]
            airborne = not c['upward_load_bodies'] and bool(c['sides'])
            valid_sides = c['sides']
            self._violation('bimanual_carry', airborne and valid_sides != {'left', 'right'}, dt,
                            '离开支撑后的搬运未保持规定双手控制',
                            dict(object=name, contact_sides=sorted(c['sides']), waist_sides=sorted(c['waist'])))
        if self.task_id in ('I09', 'R10'):
            items = self.objects[:3] if self.task_id == 'I09' else self.objects[1:3]
            item_bodies = set().union(*(self.groups[n] for n in items))
            held = {n for n in items if contacts[n]['hands'] and not (contacts[n]['upward_load_bodies'] - item_bodies)}
            # A second item supported by the first is still being transported;
            # basket/cart-supported contents are deliberately outside this graph.
            for _ in items:
                held_bodies = set().union(*(self.groups[n] for n in held)) if held else set()
                held.update(n for n in items if contacts[n]['upward_load_bodies'] & held_bodies)
            self._violation('one_item_at_a_time', len(held) > 1, dt, '多个指定物体同时转运，违反逐件操作',
                            dict(simultaneously_held=sorted(held)))
        if self.task_id == 'H10':
            pedal, lid = self.objects[3], self.objects[2]
            angle = self._joint(lid)
            if angle is None:
                self._missing('pedal_linkage', '踏板垃圾桶缺少可测开盖关节')
            elif abs(angle) >= self.thresholds['pedal_open_angle_rad']:
                self._foot_open_seen |= contacts[pedal]['foot']
                self._violation('foot_pedal_opens_lid', bool(contacts[lid]['hands']) and not contacts[pedal]['foot'],
                                dt, '使用手直接开盖而非脚踏开盖', dict(lid_angle_rad=angle))

    def quality_contact_frame(self, *, copy_frame=True):
        """Cached physics contacts. Internal same-thread consumers may borrow.

        copy_frame=False is a read-only borrowed frame; capture_step replaces
        its list instead of mutating a previously returned list. The public
        default remains detached for callers that may edit their evidence.
        """
        return dict(sim_time=self._last_capture, dt_s=self._quality_contact_dt,
                    sequence=self._capture_calls, contacts=(copy.deepcopy(self._quality_contacts)
                                                           if copy_frame else self._quality_contacts),
                    force_threshold_n=self.thresholds['contact_force_n'],
                    available=self._last_capture is not None and self._system_error is None)

    def _state(self, name):
        if name not in self._state_cache:
            lo, hi = self._bounds(name)
            b = self.m.body(name).id
            c = self._contact_snapshot[name]
            v, w = self.evaluator.speed(name)
            velocity_available = True
            center = (lo + hi) / 2
            # Soft anchor bodies do not represent deformable center velocity.
            from humanoidbench.deformable import flex_id
            if flex_id(self.m, name) >= 0:
                previous = self._previous_positions.get(name)
                velocity_available = bool(previous and self.d.time > previous[0])
                v = (float(np.linalg.norm(center - previous[1]) / max(1e-9, self.d.time - previous[0]))
                     if velocity_available else 0.)
            self._previous_positions[name] = (float(self.d.time), center.copy())
            delta = float(lo[2] - self.initial[name]['bottom'])
            self._seen[name]['max_lift'] = max(delta, self._seen[name]['max_lift'])
            displacement = float(np.linalg.norm(center-self.initial[name]['center']))
            if c['hands'] and not c['upward_load_bodies'] and displacement >= self.thresholds['lift_m']:
                self._seen[name]['acquired'] = True
            self._state_cache[name] = dict(lo=lo, hi=hi, center=center, v=v, w=w, contact=c,
                                           lift=delta, up=float(self.d.xmat[b, 8]), velocity_available=velocity_available)
        return self._state_cache[name]

    def _held(self, name, rule):
        s = self._state(name)
        c = s['contact']
        sides = c['waist'] if rule.get('waist') else c['handles'] if rule.get('handle') else c['sides']
        wanted = {'left', 'right'} if rule.get('hand') == 'both' else None
        controlled = wanted.issubset(sides) if wanted else bool(c['handles'] if rule.get('handle') else c['hands'])
        if rule.get('single_vertical'):
            controlled &= len(self._load_bearing_sides(name, c)) <= 1 and self._long_vertical(name)
        return bool(controlled), s

    def _long_vertical(self, name):
        b = self.m.body(name).id
        axis = self._long_axes[name]
        return abs(float(self.d.xmat[b].reshape(3, 3)[2, axis])) >= self.thresholds['upright_cos']

    def _pan_surface_coverage(self, name, destination, footprint, surface_z):
        """Project the pan base onto the actual tabletop, including its edges.

        A mostly supported circular base and an interior COM may be stable even
        when a small segment extends past the edge. This is H03-only geometry;
        force, release and duration checks remain in the placement predicate.
        """
        # observe() replaces the state cache for each measurement. Share this
        # pure geometry result across above/place/terminal in that measurement.
        if getattr(self, '_pan_coverage_state', None) is not self._state_cache:
            self._pan_coverage_state = self._state_cache
            self._pan_coverage_cache = {}
        key = (name, destination, footprint, surface_z)
        if key in self._pan_coverage_cache:
            return self._pan_coverage_cache[key]
        tops = []
        for gid in self.geometry.ids(destination):
            if self.m.geom_type[gid] != mujoco.mjtGeom.mjGEOM_BOX:
                continue
            size = self.m.geom_size[gid]
            rotation = self.d.geom_xmat[gid].reshape(3, 3)
            if size[2] >= .09 or min(size[:2]) <= .08 or abs(rotation[2, 2]) < .99:
                continue
            _, hi = self.geometry.geom_bounds(gid)
            if abs(float(hi[2])-surface_z) <= .01:
                tops.append(gid)
        if not tops:
            self._pan_coverage_cache[key] = None
            return None  # Unknown support shape: retain strict bounds policy.
        top = max(tops, key=lambda gid: np.prod(self.m.geom_size[gid, :2]))
        rotation = self.d.geom_xmat[top].reshape(3, 3)
        center = self.d.geom_xpos[top]
        half = self.m.geom_size[top, :2]
        pan_rotation = self.d.geom_xmat[footprint].reshape(3, 3)
        radius, height = self.m.geom_size[footprint, :2]
        angles = np.arange(96)*(2*np.pi/96)
        local = np.column_stack((radius*np.cos(angles), radius*np.sin(angles),
                                 np.full(96, -height)))
        polygon = ((local @ pan_rotation.T + self.d.geom_xpos[footprint] - center) @ rotation)[:, :2]

        def area(points):
            if len(points) < 3:
                return 0.
            return abs(float(np.dot(points[:, 0], np.roll(points[:, 1], -1))
                             - np.dot(points[:, 1], np.roll(points[:, 0], -1))))*.5

        original_area = area(polygon)
        clipped = polygon
        boundaries = () if np.all(np.abs(polygon) <= half) else ((0, -1), (0, 1), (1, -1), (1, 1))
        for axis, sign in boundaries:
            output = []
            if not len(clipped):
                break
            previous = clipped[-1]
            previous_distance = sign*previous[axis]-half[axis]
            for current in clipped:
                distance = sign*current[axis]-half[axis]
                if (distance <= 0) != (previous_distance <= 0):
                    fraction = previous_distance/(previous_distance-distance)
                    output.append(previous+fraction*(current-previous))
                if distance <= 0:
                    output.append(current)
                previous, previous_distance = current, distance
            clipped = np.asarray(output)
        coverage = area(clipped)/original_area if original_area > 1e-10 else 0.
        com = (self.d.subtree_com[self.m.body(name).id]-center) @ rotation
        com_inside = bool(np.all(np.abs(com[:2]) <= half+1e-6))
        minimum = self.thresholds.get('h03_pan_min_table_coverage', .90)
        result = dict(table_coverage_ratio=float(np.clip(coverage, 0., 1.)),
                      required_table_coverage_ratio=minimum,
                      com_inside_actual_table=com_inside, com_in_table_frame_m=com.tolist(),
                      actual_table_half_extents_m=half.tolist(),
                      actual_tabletop_geom=self.m.geom(top).name)
        self._pan_coverage_cache[key] = result
        return result

    def _placement(self, name, destination, mode='surface', *, above=False, near=False):
        if self.task_id == 'O05' and (destination, mode) not in self._frozen_regions:
            return False, dict(reason='missing_authored_meeting_tabletop')
        s = self._state(name)
        a, b = self._frozen_regions.get((destination, mode), (None, None))
        if a is None:
            a, b = self.geometry.region(destination, mode)
        tolerance = self.thresholds['placement_approach_m'] if near else self.thresholds['placement_xy_tol_m']
        # H08 fruit meshes and the basin collision rim differ by a few millimetres.
        # Keep support/release/stability mandatory; allow 1 cm extra XY rim tolerance.
        if self.task_id == 'H08' and mode == 'inside' and not near:
            tolerance += .01
        xy_lo, xy_hi = s['lo'], s['hi']
        footprint = self._placement_footprints.get(name) if mode == 'surface' else None
        if footprint is not None:
            xy_lo, xy_hi = self.geometry.geom_bounds(footprint)
        xy = bool(np.all(xy_lo[:2] >= a[:2] - tolerance)
                  and np.all(xy_hi[:2] <= b[:2] + tolerance))
        o05_overhang = self.task_id == 'O05' and not near
        o05_deposit = self.task_id == 'O05' and not above and not near
        if o05_overhang:
            # O05 user contract: actual stable tabletop support is sufficient.
            # Apply the same XY overlap to transport-above and final deposit:
            # otherwise a direct edge deposit would be blocked by phase 2.
            # Above still requires bimanual holding, prior acquisition, its
            # original height/hold tests; deposit still needs real support.
            xy = bool(np.all(xy_hi[:2] >= a[:2] - tolerance)
                      and np.all(xy_lo[:2] <= b[:2] + tolerance))
        coverage = self._pan_surface_coverage(name, destination, footprint, float(a[2])) if footprint is not None and not near else None
        if coverage is not None:
            xy = (coverage['table_coverage_ratio'] >= coverage['required_table_coverage_ratio']
                  and coverage['com_inside_actual_table'])
        placement_bottom = float(xy_lo[2] if footprint is not None else s['lo'][2])
        if above or near:
            z = bool(s['hi'][2] >= a[2] - .02
                     and s['lo'][2] <= b[2] + self.thresholds['placement_above_m'])
        elif mode == 'inside':
            z = bool(s['lo'][2] >= a[2] - self.thresholds['placement_z_tol_m']
                     and s['hi'][2] <= b[2] + self.thresholds['placement_z_tol_m'])
        else:
            z = bool(abs(placement_bottom - a[2]) <= self.thresholds['placement_z_tol_m'])
        valid_supports = [p for p in s['contact']['support_contacts']
                          if p['normal_on_object_z'] >= self.thresholds['support_normal_z_min']
                          and p['position'][2] <= placement_bottom + self.thresholds['bottom_contact_tol_m']]
        if o05_deposit:
            authored = self.task.get('goals', {}).get('placement', {}).get(destination, {})
            tabletop = authored.get('support_geom')
            tabletop_id = (mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, tabletop)
                           if tabletop else -1)
            valid_supports = [p for p in valid_supports
                              if tabletop_id >= 0 and p.get('support_geom_id') == tabletop_id]
        support_load = sum(p['force_on_object_world_n'][2] for p in valid_supports
                           if p['body_id'] in self.groups[destination])
        required_support_load = self.thresholds['contact_force_n']
        if footprint is not None:
            weight = self.m.body_subtreemass[self.m.body(name).id]*np.linalg.norm(self.m.opt.gravity)
            required_support_load = max(required_support_load, weight*self.thresholds.get('h03_pan_min_table_load_fraction', .10))
        support = bool(support_load >= required_support_load)
        if mode == 'beside':
            support = bool(valid_supports)
        relative_v, relative_w = s['v'], s['w']
        # Support motion is judged in its own frame (cart and running conveyor).
        if not above and not near:
            va, vb = np.zeros(6), np.zeros(6)
            for n, v in ((name, va), (destination, vb)):
                mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_BODY, self.m.body(n).id, v, 0)
            relative_v = float(np.linalg.norm(va[3:] - vb[3:])) if name != 'H_doll_floor' else s['v']
            relative_w = float(np.linalg.norm(va[:3] - vb[:3]))
        released = not s['contact']['sides']
        stable = s['velocity_available'] and relative_v <= self.thresholds['linear_speed_mps'] and relative_w <= self.thresholds['angular_speed_rps']
        ok = xy and z and (True if above or near else support and released and stable)
        ev = dict(location_ok=xy and z, released=released, destination_support=support, destination_support_force_n=support_load,
                  linear_speed_mps=s['v'], relative_speed_mps=relative_v, angular_speed_rps=s['w'], relative_angular_speed_rps=relative_w,
                  velocity_available=s['velocity_available'],
                  placement_xy_tolerance_m=tolerance, object_bounds=[s['lo'].tolist(), s['hi'].tolist()], target_region=[a.tolist(), b.tolist()])
        if o05_overhang:
            ev.update(partial_overhang_allowed=True,
                      placement_xy_basis='basket/table region overlap')
        if o05_deposit:
            ev['required_tabletop_geom'] = tabletop
        if footprint is not None:
            ev.update(placement_xy_bounds=[xy_lo.tolist(), xy_hi.tolist()],
                      placement_xy_basis='pan_bottom_footprint',
                      placement_footprint_geom=self.m.geom(footprint).name,
                      handle_overhang_allowed=True, support_bottom_z_m=placement_bottom,
                      required_destination_support_force_n=float(required_support_load))
            if coverage is not None:
                ev.update(coverage)
        return bool(ok), ev

    def _robot_stable(self):
        if self.pelvis < 0:
            raise ValueError('缺少机器人稳定状态')
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_BODY, self.pelvis, velocity, 0)
        up = float(self.d.xmat[self.pelvis, 8])
        stable = (up >= self.thresholds['upright_cos'] and np.linalg.norm(velocity[3:]) <= self.thresholds['linear_speed_mps']
                  and np.linalg.norm(velocity[:3]) <= self.thresholds['angular_speed_rps'])
        return bool(stable), dict(pelvis_up_cos=up, pelvis_linear_speed_mps=float(np.linalg.norm(velocity[3:])))

    def _push(self, rule, parked, physical_only=False):
        name = rule['object']
        s = self._state(name)
        goal = self.task.get('goals', {}).get('push', {}).get(name, {}).get('position_xy')
        if goal is None and rule.get('destination'):
            a, b = self._frozen_regions.get((rule['destination'], 'beside'), (None, None))
            if a is None:
                a, b = self.geometry.region(rule['destination'], 'beside')
            goal = ((a + b) / 2)[:2]
        if goal is None:
            raise ValueError('缺少明确推行目标区域绑定')
        distance = float(np.linalg.norm(s['center'][:2] - goal))
        movement = float(np.linalg.norm(s['center'][:2] - self.initial[name]['center'][:2]))
        touched = self._seen[name]['handle_seen']
        ok = distance <= self.thresholds['push_goal_radius_m']
        if not physical_only:
            ok &= movement >= self.thresholds['push_motion_m'] and touched
        if parked:
            ok &= s['v'] <= self.thresholds['linear_speed_mps'] and s['w'] <= self.thresholds['angular_speed_rps']
        return bool(ok), dict(target_distance_m=distance, displacement_m=movement, handle_control_observed=touched,
                              goal_xy=list(goal), linear_speed_mps=s['v'], angular_speed_rps=s['w'])

    def _robot_cross(self, stable):
        if self._door is None:
            raise ValueError('缺少可测门洞平面')
        corners = []
        for g in self.robot_geoms:
            a, b = self.geometry.geom_bounds(int(g))
            corners.extend((a, b))
        points = np.asarray(corners)
        door = self._door
        signed = (points - door['center']) @ door['normal']
        across = float(signed.min()) >= self.thresholds['door_cross_margin_m']
        tangent = (points - door['center']) @ door['tangent']
        # Aperture is checked at crossing, then retained; no extra destination.
        pelvis_signed = float((self.d.xpos[self.pelvis] - door['center']) @ door['normal'])
        aperture = float(np.max(np.abs(tangent))) <= door['width'] / 2 + self.thresholds['door_aperture_tol_m']
        if abs(pelvis_signed) <= .35 and aperture:
            self._door['aperture_seen'] = True
        ok = across and self._door.get('aperture_seen', False)
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_BODY, self.pelvis, vel, 0)
        if stable:
            ok &= np.linalg.norm(vel[3:]) <= self.thresholds['linear_speed_mps']
        return bool(ok), dict(full_body_door_plane_min_m=float(signed.min()), pelvis_plane_m=pelvis_signed,
                              aperture_observed=self._door.get('aperture_seen', False),
                              current_aperture_ok=aperture, pelvis_speed_mps=float(np.linalg.norm(vel[3:])))

    def _ink(self):
        board = getattr(self.env, 'whiteboard', None)
        if board is None or not getattr(board, 'marks', None):
            raise ValueError('缺少实际笔迹几何及擦除状态')
        if self._ink_weights is not None:
            weights = self._ink_weights
            remaining = float(weights[~np.asarray(board.erased, dtype=bool)].sum()/weights.sum())
            return remaining <= self.thresholds['ink_remaining_fraction'], dict(remaining_ink_area_fraction=remaining,
                                ink_marks_total=len(weights), measurement='area-weighted actual authored ink state')
        weights = []
        for geoms in board.geoms:
            area = 0.
            for g in geoms:
                mesh = int(self.m.geom_dataid[g])
                if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and mesh >= 0:
                    a, n = self.m.mesh_faceadr[mesh], self.m.mesh_facenum[mesh]
                    va = self.m.mesh_vertadr[mesh]
                    pts = self.m.mesh_vert[va:va + self.m.mesh_vertnum[mesh]]
                    faces = self.m.mesh_face[a:a + n]
                    tri = pts[faces]
                    area += float(np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1).sum()/2)
                else:
                    ext = np.sort(self.m.geom_size[g])
                    area += float(4*ext[-1]*ext[-2])
            weights.append(area)
        weights = np.asarray(weights)
        if weights.sum() <= 0 or len(weights) != len(board.erased):
            raise ValueError('实际笔迹面积不可测')
        self._ink_weights = weights
        remaining = float(weights[~np.asarray(board.erased, dtype=bool)].sum()/weights.sum())
        return remaining <= self.thresholds['ink_remaining_fraction'], dict(remaining_ink_area_fraction=remaining,
                            ink_marks_total=len(weights), measurement='area-weighted actual authored ink state')

    def _evaluate(self, rule):
        kind, name = rule['kind'], rule['object']
        if kind in ('cross', 'cross_stable'):
            return self._robot_cross(kind == 'cross_stable')
        if name not in self.initial:
            raise ValueError(f'缺少目标初态：{name}')
        held, s = self._held(name, rule)
        c = s['contact']
        ev = dict(object=name, contact_sides=sorted(c['sides']), hand_sides=sorted(c['hands']),
                  handle_sides=sorted(c['handles']), waist_sides=sorted(c['waist']),
                  lift_m=s['lift'], linear_speed_mps=s['v'], angular_speed_rps=s['w'], velocity_available=s['velocity_available'])
        ev['side_upward_load_n'] = c['side_upward_load_n']
        if kind == 'contact':
            ok = held
        elif kind == 'door_contact':
            # The H07 washer door has no handle. A recorded hand/door contact
            # establishes this event even after the hand has moved away.
            ok = self._seen[name]['hand_contact_seen']
            ev.update(hand_contact_observed=bool(ok), control_basis='door_body_hand_contact')
        elif kind == 'door_open':
            value = self._joint(name)
            if value is None:
                raise ValueError('缺少洗衣机门铰链测量')
            delta = abs(value-(self._joint_initial[name] or 0.))
            touched = self._seen[name]['hand_contact_seen']
            stable = (s['velocity_available'] and s['v'] <= self.thresholds['linear_speed_mps']
                      and s['w'] <= self.thresholds['angular_speed_rps'])
            ok = touched and delta >= self.thresholds['open_angle_rad']
            if rule.get('retain'):
                ok &= stable
            ev.update(joint_open_delta_rad=delta, hand_contact_observed=touched,
                      stable=bool(stable), control_basis='door_body_hand_contact')
        elif kind in ('acquire', 'hold'):
            no_support = not c['upward_load_bodies']
            # Removing a shelf object horizontally also counts as acquisition.
            displacement = float(np.linalg.norm(s['center']-self.initial[name]['center']))
            ok = held and no_support and (s['lift'] >= self.thresholds['lift_m'] or displacement >= self.thresholds['lift_m'])
            if rule.get('vertical_lift'):
                ok &= s['lift'] >= self.thresholds['lift_m']
            if ok:
                self._seen[name]['acquired'] = True
            ev.update(no_environment_support=no_support, displacement_m=displacement,
                      required_lift_m=self.thresholds['lift_m'],
                      vertical_lift_required=bool(rule.get('vertical_lift')))
            if rule.get('single_vertical'):
                ok &= self._file_extracted
                ev['fully_extracted_from_cabinet'] = self._file_extracted
            if kind == 'hold':
                ok &= s['velocity_available'] and s['v'] <= self.thresholds['linear_speed_mps'] and s['w'] <= self.thresholds['angular_speed_rps']
        elif kind == 'handle':
            ok = bool(c['handles'])
        elif kind in ('above', 'near'):
            location, details = self._placement(name, rule['destination'], rule.get('mode', 'surface'), above=True, near=kind == 'near')
            ok = location and held and self._seen[name]['acquired']
            if rule.get('long_axis_vertical'):
                ok &= self._long_vertical(name)
            ev.update(details)
        elif kind == 'place':
            ok, details = self._placement(name, rule['destination'], rule.get('mode', 'surface'))
            ev.update(details)
            if rule.get('foot_required'):
                ok &= self._foot_open_seen
                ev['foot_pedal_open_observed'] = self._foot_open_seen
                # The lid need only have been open during the deposit, not after
                # the final required pedal-release phase.
                if ok and abs(self._joint(rule['lid']) or 0.) > self.thresholds['pedal_open_angle_rad']:
                    self._seen[name]['deposited_open'] = True
                ok &= self._seen[name].get('deposited_open', False)
        elif kind in ('upright', 'upright_release'):
            upright = s['up'] >= self.thresholds['upright_cos']
            ok = upright
            if kind == 'upright_release':
                original_support = self._initial_supports[name]
                if not original_support:
                    raise ValueError('缺少原操作面支撑身份')
                bottom_contacts = [p for p in c['support_contacts'] if p['body_id'] in original_support
                                   and p['normal_on_object_z'] >= self.thresholds['support_normal_z_min']
                                   and abs(p['position'][2]-s['lo'][2]) <= self.thresholds['bottom_contact_tol_m']
                                   and abs(p['position'][2] - self._initial_support_heights[name][p['body_id']])
                                       <= self.thresholds['placement_z_tol_m']]
                ok &= (not c['sides'] and bool(bottom_contacts) and s['v'] <= self.thresholds['linear_speed_mps']
                       and s['w'] <= self.thresholds['angular_speed_rps']
                       and abs(s['lo'][2] - self.initial[name]['bottom']) <= .12)
                ev.update(original_support_bodies=[self.m.body(b).name for b in sorted(original_support)],
                          original_support_heights_m={self.m.body(b).name: height
                              for b, height in self._initial_support_heights[name].items()},
                          bottom_contacts=bottom_contacts)
            ev.update(upright=upright, released=not c['sides'], environment_support=bool(c['support_bodies']))
        elif kind in ('open', 'open_any'):
            doors = rule.get('doors', [name])
            if not any(self._handle_sites.get(n, -1) >= 0 for n in doors):
                raise ValueError('缺少可定位的门把手物理测量点')
            values = {n: abs((self._joint(n) or 0.) - (self._joint_initial[n] or 0.)) for n in doors}
            before = {n: (self._seen[n]['handle_first_delta'] is not None
                          and self._seen[n]['handle_first_delta'] <= self.thresholds['open_handle_precontact_max_rad']) for n in doors}
            ok = any(v >= self.thresholds['open_angle_rad'] and before[n] for n, v in values.items())
            if self.task_id == 'H08':
                # H08's rubric requires an opening sufficient to retrieve the apple,
                # not contact with a small handle-site sphere before a fixed angle.
                # DEX3 fingers can load the door panel while wrapping the handle.
                # Keep real hand/handle contact and measured opening requirements;
                # retain the stricter precontact evidence as diagnostics only.
                controlled = {n: bool(self._seen[n]['hand_contact_seen'] or
                                      self._seen[n]['handle_seen']) for n in doors}
                ok = any(v >= self.thresholds['open_angle_rad'] and controlled[n]
                         for n, v in values.items())
                ev.update(door_hand_control_observed=controlled,
                          opening_policy='h08_hand_contact_and_opening_v2',
                          handle_precontact_required=False)
            ev.update(joint_open_deltas_rad=values, handle_control_observed={n: self._seen[n]['handle_seen'] for n in doors})
            ev['handle_contact_preceded_opening'] = before
            ev['first_handle_contact_open_delta_rad'] = {n: self._seen[n]['handle_first_delta'] for n in doors}
        elif kind in ('board_contact', 'magnet'):
            destination = rule['destination']
            touching = bool(self.groups[destination] & c['contact_bodies'])
            if kind == 'magnet' or self.task_id == 'O03':
                magnet = getattr(self.env, 'magnet', None)
                if magnet is None or getattr(magnet, 'board', -1) < 0:
                    raise ValueError('缺少磁吸机制状态')
                force = float(np.linalg.norm(magnet.previous))
                ev['magnetic_force_n'] = force
                if kind == 'magnet':
                    ok = (touching and not c['sides'] and force >= self.thresholds['magnetic_force_n']
                          and s['v'] <= self.thresholds['linear_speed_mps'] and s['w'] <= self.thresholds['angular_speed_rps'])
                else:
                    # O03-02 establishes attachment; O03-03 separately verifies
                    # a released, stable one-second hold. Requiring simultaneous
                    # hand/board contacts here misses genuine attachment when
                    # the hand releases as the magnet pulls the eraser in.
                    acquired = bool(self._completed.get('O03-01', False))
                    ok = touching and acquired and force >= self.thresholds['magnetic_force_n']
                    ev.update(acquire_completed=acquired,
                              attachment_policy='board_contact_and_magnet_after_acquire',
                              hand_contact_required=False)
            else:
                ok = touching and bool(c['hands'])
            ev['board_contact'] = touching
        elif kind == 'wipe':
            ok, details = self._ink()
            ev.update(details)
        elif kind == 'push_contact':
            ok = bool(c['handles'])
        elif kind in ('push_enter', 'park'):
            ok, details = self._push(rule, kind == 'park')
            ev.update(details)
        elif kind in ('pedal', 'pedal_release'):
            angle = self._joint(rule['lid'])
            if angle is None:
                raise ValueError('缺少垃圾桶盖关节')
            ok = (self._foot_open_seen and c['foot'] and abs(angle) >= self.thresholds['pedal_open_angle_rad']
                  if kind == 'pedal' else self._foot_open_seen and not c['foot'] and abs(angle) <= self.thresholds['pedal_closed_angle_rad'])
            ev.update(foot_contact=c['foot'], foot_open_observed=self._foot_open_seen, lid_angle_rad=angle)
            if kind == 'pedal_release':
                pedal = self._joint(name)
                if pedal is None:
                    raise ValueError('缺少踏板自身关节复位测量')
                stable, details = self._robot_stable()
                delta = abs(pedal-(self._joint_initial[name] or 0.))
                ok &= delta <= self.thresholds['pedal_reset_tol_rad'] and stable
                ev.update(pedal_joint_reset_delta_rad=delta, **details)
        else:
            raise ValueError('未知阶段观测类型 ' + kind)
        if rule.get('contents'):
            container = self.objects[1] if self.task_id == 'H09' else self.objects[3]
            contents = {item: self._placement(item, container, 'inside')[0] for item in rule['contents']}
            ok &= all(contents.values())
            ev['contained_items'] = contents
        if rule.get('cargo'):
            cargo, cart, mode = rule['cargo']
            cargo_ok, details = self._placement(cargo, cart, mode)
            ok &= cargo_ok
            ev['cargo'] = dict(object=cargo, supported_released_stable=cargo_ok, **details)
        return bool(ok), ev

    def _terminal_evaluate(self, rule):
        """Current goal only; missing operation history is reviewed separately."""
        kind, name = rule['kind'], rule['object']
        if kind in ('open', 'door_open'):
            value = self._joint(name)
            if value is None:
                raise ValueError('缺少开门关节')
            delta = abs(value - (self._joint_initial[name] or 0.))
            if self.task_id == 'H07':
                state = self._state(name)
                stable = (state['velocity_available'] and state['v'] <= self.thresholds['linear_speed_mps']
                          and state['w'] <= self.thresholds['angular_speed_rps'])
                return bool(delta >= self.thresholds['open_angle_rad'] and stable), dict(
                    object=name, joint_open_delta_rad=delta, stable=bool(stable),
                    velocity_available=state['velocity_available'],
                    linear_speed_mps=state['v'], angular_speed_rps=state['w'])
            return delta >= self.thresholds['open_angle_rad'], dict(object=name, joint_open_delta_rad=delta)
        if kind == 'pedal_release':
            angle = self._joint(rule['lid'])
            if angle is None:
                raise ValueError('缺少垃圾桶盖关节')
            pedal = self._joint(name)
            if pedal is None:
                raise ValueError('缺少踏板自身关节复位测量')
            foot = self._contact_snapshot[name]['foot']
            stable, details = self._robot_stable()
            delta = abs(pedal-(self._joint_initial[name] or 0.))
            ok = abs(angle) <= self.thresholds['pedal_closed_angle_rad'] and not foot and delta <= self.thresholds['pedal_reset_tol_rad'] and stable
            return bool(ok), dict(lid_angle_rad=angle, foot_contact=foot, pedal_joint_reset_delta_rad=delta, **details)
        if kind == 'park':
            ok, ev = self._push(rule, True, physical_only=True)
            if rule.get('cargo'):
                cargo, cart, mode = rule['cargo']
                cargo_ok, detail = self._placement(cargo, cart, mode)
                ok &= cargo_ok
                ev['cargo'] = detail
            if rule.get('contents'):
                container = self.objects[3]
                ev['contained_items'] = {item: self._placement(item, container, 'inside')[0] for item in rule['contents']}
                ok &= all(ev['contained_items'].values())
            return bool(ok), ev
        copy_rule = {k: v for k, v in rule.items() if k not in ('foot_required', 'after')}
        return self._evaluate(copy_rule)

    def _advance_phase_hold(self, pid, rule, current, evidence, dt, available=True):
        """Keep short H03 transport contact dropouts out of the credited time.

        Gripping a handle can alternate solved contacts while the hand still
        carries the pan. A bounded missing-contact interval may preserve prior
        evidence, but only a new measured contact can add time or finish the
        phase. Position/prerequisite loss and unobserved time always reset it.
        """
        duration = self._durations.get(pid, 0.)
        if self.task_id == 'H03' and pid == 'H03-02' and rule.get('handle'):
            limit = self.thresholds['h03_transport_contact_gap_s']
            gap = self._phase_contact_gaps.get(pid, 0.)
            eligible = (available and evidence.get('location_ok') is True
                        and evidence.get('prerequisites', {}).get('satisfied') is True)
            sampled = dt <= 1.5/self.thresholds['sample_hz'] + 1e-9
            if not eligible or not sampled:
                duration, gap = 0., 0.
            elif current:
                duration += dt
                gap = 0.
            else:
                gap += dt
                if gap > limit + 1e-9:
                    duration = 0.
            self._phase_contact_gaps[pid] = gap
            evidence.update(contact_gap_s=gap, allowed_contact_gap_s=limit,
                            hold_time_basis='measured contact only; short dropouts preserve but add no time',
                            contact_timing_sample_available=sampled)
        else:
            duration = duration + dt if current else 0.
        self._durations[pid] = duration
        return duration

    def observe(self):
        if not self.started:
            self.start()
        now = float(self.d.time)
        if self._last_observe is not None and now < self._last_observe:
            raise RuntimeError('Simulation reset detected: call observer.start() after each reset')
        invalid = self._system_error or not math.isfinite(now) or not all(np.isfinite(a).all() for a in (self.d.qpos, self.d.qvel, self.d.ctrl))
        if not invalid and self._last_observe is not None and now - self._last_observe < 1/self.thresholds['sample_hz'] - 1e-9:
            return copy.deepcopy(self._last_output)
        started = time.perf_counter()
        previous_capture = self._last_capture
        self.capture_step()
        if self._system_error:
            finite_time = now if math.isfinite(now) else self._last_observe if self._last_observe is not None else self._start_time
            output = dict(sim_time=finite_time, valid=False,
                          system_error=copy.deepcopy(self._system_error), task_id=self.task_id,
                          phases={}, terminal=False, terminal_available=False, constraints_ok=self.constraints_ok,
                          fatal_events=list(self.events.values()), unavailable=list(self.unavailable.values()), metrics={})
            self._last_observe, self._last_output = now, copy.deepcopy(output)
            return output
        dt = max(0., now - self._last_observe) if self._last_observe is not None else 0.
        self._bounds_cache, self._state_cache = {}, {}
        if self._file_source_bounds is not None and not self._file_extracted:
            source_lo, source_hi = self._file_source_bounds
            file_lo, file_hi = self._bounds(self.objects[2])
            self._file_extracted = bool(np.any(file_hi[:2] < source_lo[:2] - .01)
                                        or np.any(file_lo[:2] > source_hi[:2] + .01))
        phases = {}
        for index, rule in enumerate(self.rules, 1):
            pid = f'{self.task_id}-{index:02d}'
            available = True
            try:
                current, evidence = self._evaluate(rule)
                prerequisites = [f'{self.task_id}-{p+1:02d}' for p in rule.get('after', ())]
                if prerequisites:
                    satisfied = all(self._completed.get(p, False) for p in prerequisites)
                    evidence['prerequisites'] = dict(phase_ids=prerequisites, satisfied=satisfied)
                    current &= satisfied
            except (ValueError, KeyError, IndexError) as exc:
                current, evidence, available = False, {}, False
                self._missing('phase:' + pid, f'{pid} 测量缺失：{exc}', phase_id=pid)
            required = (self.thresholds['hold_s'] if rule.get('retain') or rule['kind'] in ('open', 'open_any', 'cross', 'pedal')
                        else self.thresholds['grasp_hold_s'])
            self._advance_phase_hold(pid, rule, current, evidence, dt, available)
            complete_now = current and self._durations[pid] >= required
            if rule.get('retain'):
                complete = complete_now
            else:
                self._completed[pid] = self._completed.get(pid, False) or complete_now
                complete = self._completed[pid]
            reason = (self._rubric.get(pid, {}).get('failure') or '当前物理完成条件或保持时长未达标') if not complete else ''
            evidence.update(current=current, hold_seconds=self._durations[pid], required_hold_seconds=required,
                            predicate=rule['kind'], sample_hz=self.thresholds['sample_hz'])
            phases[pid] = dict(complete=bool(complete), available=available, evidence=evidence, reason=reason)
        # Generic out-of-scene loss is irreversible. H04's drop off its original
        # work surface is confirmed in capture_step(); other tasks retain their
        # release/deposit semantics (including H10's intentional deposit).
        for name in self.names:
            if name not in self.initial:
                continue
            b = self.m.body(name).id
            j = int(self.m.body_jntadr[b])
            if j < 0 or self.m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
                continue
            p = self.d.xpos[b]
            margin = self.thresholds['target_outside_margin_m']
            if p[2] < self.thresholds['target_lost_below_floor_m']:
                self._fatal('target_lost:' + name, '指定物体落到场景地面以下，无法恢复', dict(object=name, position=p.tolist()))
            elif np.any(p[:2] < -margin) or np.any(p[:2] > np.asarray(self.env.size[:2]) + margin):
                self._fatal('target_outside:' + name, '指定物体越出场景可恢复边界', dict(object=name, position=p.tolist()))
        for i, (b, height, initial_up, duration) in enumerate(self._neighbors):
            drop = height - float(self.d.xpos[b, 2])
            up = float(self.d.xmat[b].reshape(3, 3)[:, 2] @ initial_up)
            duration = duration + dt if up <= self.thresholds['neighbour_topple_cos'] else 0.
            self._neighbors[i] = (b, height, initial_up, duration)
            if duration >= self.thresholds['neighbour_confirm_s']:
                self._fatal('neighbour_toppled:' + self.m.body(b).name, '非目标码垛发生确认倾覆',
                            dict(object=self.m.body(b).name, drop_m=drop, up_cos=up, sustained_s=duration))
        if self.pelvis >= 0:
            p = self.d.xpos[self.pelvis].copy()
            if self._last_robot is not None:
                self._robot_path += float(np.linalg.norm(p[:2]-self._last_robot[:2]))
            self._last_robot = p
        terminal_evidence, terminal_checks = {}, []
        for index, rule in enumerate(self.rules, 1):
            if not rule.get('retain'):
                continue
            pid = f'{self.task_id}-{index:02d}'
            try:
                current, ev = self._terminal_evaluate(rule)
                self._terminal_durations[pid] = self._terminal_durations.get(pid, 0.) + dt if current else 0.
                done = current and self._terminal_durations[pid] >= self.thresholds['hold_s']
                ev.update(current=current, hold_seconds=self._terminal_durations[pid], required_hold_seconds=self.thresholds['hold_s'])
            except (ValueError, KeyError, IndexError) as exc:
                done, ev = False, dict(unavailable=str(exc))
                self._missing('terminal:' + pid, f'最终目标测量缺失：{exc}', phase_id=pid)
            terminal_checks.append(done)
            terminal_evidence[pid] = ev
        terminal = bool(terminal_checks) and all(terminal_checks)
        output = dict(sim_time=now, task_id=self.task_id, phases=phases, terminal=bool(terminal),
                      terminal_available=not any(u['required'] for u in self.unavailable.values()),
                      constraints_ok=bool(self.constraints_ok), fatal_events=list(self.events.values()),
                      terminal_evidence=terminal_evidence,
                      terminal_reason='' if terminal else '最终目标关系或保持时长尚未全部达标',
                      unavailable=list(self.unavailable.values()),
                      metrics=dict(robot_path_m=self._robot_path, observer_elapsed_ms=(time.perf_counter()-started)*1000,
                                   sampled=True, dt_s=dt, sample_hz=self.thresholds['sample_hz'],
                                   capture_calls=self._capture_calls, max_capture_dt_s=self._max_capture_dt,
                                   constraint_evidence=copy.deepcopy(self.constraint_evidence),
                                   target_region_provenance=copy.deepcopy(self._region_provenance),
                                   largest_unexpected_contact=copy.deepcopy(self._largest_collision),
                                   capture_step_called_between_samples=previous_capture is not None and previous_capture > (self._last_observe or -1),
                                   transient_detection='physics-step contacts when capture_step is called; otherwise sampled only'))
        self._last_observe, self._last_output = now, copy.deepcopy(output)
        return output
