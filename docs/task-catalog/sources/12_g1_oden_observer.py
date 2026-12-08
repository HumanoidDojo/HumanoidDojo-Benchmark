"""ODEN three-stage, read-only physical observer. Never changes robot/prop state."""
from copy import deepcopy
import hashlib
import json
import math
import re

import mujoco
import numpy as np

VERSION = 'oden_three_stage_terminal_v3_20261202'
STAGE_RATINGS = ((1, 2), (3, 3), (3, 3))
STAGE_PRODUCTS = [d*k for d,k in STAGE_RATINGS]
CONFIG = {
    'version': VERSION, 'target': 'oden_meat_balls_11',
    'approach': {'front_local_y_m': -.17, 'half_width_m': .25,
                 'distance_m': [.25, .80], 'lateral_margin_m': .20,
                 'heading_deg': 30., 'hold_s': .30},
    'grasp': {'min_normal_force_N': .005,
              'lift_m': None, 'check_lift_height': False, 'hold_s': .50, 'bamboo_only': True,
              'model': 'bamboo_primary_hand_contact', 'bamboo_force_fraction_min': .50,
              'contact_dropout_max_s': .010, 'contact_dropout_distance_m': .001,
              'dropout_time_counts': False},
    'placement': {'inner_half_xy_m': None, 'z_range_m': [.0066, .218],
                  'geometry_tolerance_m': .020, 'footprint': 'cup_inner_wall_halfspaces_and_inner_bottom',
                  'min_support_force_N': .0001,
                  'support_normal_up_min': .5, 'meat_only': True,
                  'release_required': True, 'hold_s': 0.,
                  'check_velocity': False, 'check_orientation': False,
                  'check_placement_history': False},
    'termination': {
        'torso_tilt_deg': 60., 'pelvis_min_ground_height_m': .45, 'pelvis_up_min': .65,
        'cup_tilt_deg': 80., 'drop_min_upward_force_N': .005,
        'ground_geom_names': ['floor'],
        'table_geom_names': ['table_surface', 'standing_table_top_-1', 'standing_table_top_1'],
        'require_target_release_for_drop': True,
        'failure_precedes_success': True, 'confirmation_s': 0.,
    },
    'max_observation_gap_s': .05,
    'stage_ratings': [{'difficulty': d, 'importance': k} for d,k in STAGE_RATINGS],
    'stage_budgets': [100*p/sum(STAGE_PRODUCTS) for p in STAGE_PRODUCTS],
}
CONFIG_SHA256 = hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()
STAGE_NAMES = ('走到关东煮机操作侧并面朝关东煮机',
               '夹住指定竹签、脱离外部支撑并连续保持0.5秒（无高度门槛）',
               '三颗丸子完整在纸筒允许范围内、筒内支撑且双手松开')


class OdenObserver:
    def __init__(self, m, d, candidates=('oden_meat_balls_11',)):
        if tuple(candidates) != (CONFIG['target'],):
            raise ValueError('ODEN scores only oden_meat_balls_11')
        self.m, self.d = m, d
        self.ids = [m.body(CONFIG['target']).id]
        self.target = self.ids[0]
        self.tray = m.body('oden_paper_cup').id
        self.grill = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'oden_cooker')
        self.pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'g1_pelvis')
        self.torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'g1_torso_link')
        self.meats = [g for g in range(m.ngeom) if m.geom_bodyid[g] == self.target
                      and re.search(r'_meat_\d+_col_', m.geom(g).name or '')]
        self.bamboos = [g for g in range(m.ngeom) if m.geom_bodyid[g] == self.target
                        and '_bamboo_' in (m.geom(g).name or '') and '_col_' in (m.geom(g).name or '')]
        self.meat = self.meats[0] if self.meats else -1
        self.shaft = self.bamboos[0] if self.bamboos else -1
        self.body_names = [m.body(i).name or '' for i in range(m.nbody)]
        self.geom_names = [m.geom(i).name or '' for i in range(m.ngeom)]
        # A hand includes palm and all finger descendants, but not legs/shoulders.
        self.hands = set()
        self.hand_sides = {}
        for i, name in enumerate(self.body_names):
            if (name in ('left_palm_link', 'right_palm_link') or
                    self.finger(name)[0] or int(m.body_parentid[i]) in self.hands):
                self.hands.add(i)
                side = self.finger(name)[0]
                if name in ('left_palm_link', 'right_palm_link'):side = name.split('_', 1)[0]
                self.hand_sides[i] = side or self.hand_sides.get(int(m.body_parentid[i]))
        self.floor_planes = self._floor_footprint()
        self.start()

    def _floor_footprint(self):
        """Derive the tapered, 64-sided inner cavity from actual wall meshes.

        For each wall segment its innermost side plane bounds the empty cavity;
        this follows actual archive geometry and the moving cup's local frame.
        """
        from scipy.spatial import ConvexHull
        planes = []
        for g, name in enumerate(self.geom_names):
            if not name.startswith('paper_cup_wall_') or self.m.geom_bodyid[g] != self.tray:
                continue
            mesh = self.m.geom_dataid[g]
            first, count = self.m.mesh_vertadr[mesh], self.m.mesh_vertnum[mesh]
            vertices = self.m.mesh_vert[first:first+count].copy()
            rot = np.empty(9); mujoco.mju_quat2Mat(rot, self.m.geom_quat[g])
            vertices = vertices @ rot.reshape(3,3).T + self.m.geom_pos[g]
            center = vertices.mean(axis=0)
            radial = np.array([center[0],center[1],0.]); radial /= np.linalg.norm(radial)
            # Hull outward normal of the inner face points toward the cup axis.
            equations = ConvexHull(vertices).equations
            candidates = [e for e in equations if np.dot(e[:3],radial) < -.9]
            if not candidates: continue
            e = min(candidates, key=lambda e:np.dot(e[:3],radial))
            n = -e[:3]; offset = e[3]
            planes.append((n, float(offset)))
        return planes

    def start(self):
        self.last = self.started_at = float(self.d.time)
        self.baseline = {self.target: float(self.d.xpos[self.target, 2])}
        self.completed = [False, False, False]
        self.completed_at = [None, None, None]
        self.since = {'approach': None, 'lift': None}
        self.held_side = None
        self.approach_duration = self.lift_duration = 0.
        self.max_lift_duration = 0.
        self.hold_started = self.last_confirmed_contact = None
        self.previous_direct_contact = False
        self.hold_contact_geoms = []
        self.hold_dropout_s = 0.
        self.acquired = self.lifted = self.placed = self.success = False
        self.grasped, self.raised = set(), set()
        self.held = None
        self.failure = None
        self.failure_evidence = None
        self.termination_details = {}
        self.events = []
        self.details = {}
        self.unavailable = []
        self.geometry_details = []
        for name, i in [('oden_cooker', self.grill), ('g1_pelvis', self.pelvis),
                        ('g1_torso_link', self.torso), ('oden_paper_cup', self.tray)]:
            if i < 0:self.unavailable.append(name)
        if len(self.meats) != 3 or any(self.m.geom_type[g] != mujoco.mjtGeom.mjGEOM_ELLIPSOID for g in self.meats):
            self.unavailable.append('three target meat ellipsoids')
        if len(self.bamboos) != 4:self.unavailable.append('four target bamboo collision parts')
        if len(self.floor_planes) != 64:self.unavailable.append('64 cup inner wall planes')

    @staticmethod
    def finger(name):
        match = re.match(r'^(left|right)_(finger\d+)(?:_|$)', name)
        return match.groups() if match else (None, None)

    def approach(self):
        if min(self.grill, self.pelvis, self.torso) < 0:
            return {'ready': False, 'reason': 'missing robot/grill pose'}
        cfg = CONFIG['approach']
        origin = self.d.xpos[self.grill]
        rotation = self.d.xmat[self.grill].reshape(3, 3)
        local = rotation.T @ (self.d.xpos[self.pelvis] - origin)
        distance = cfg['front_local_y_m'] - float(local[1])
        toward = (origin - self.d.xpos[self.torso])[:2]
        forward = self.d.xmat[self.torso].reshape(3, 3)[:2, 0]
        denom = np.linalg.norm(toward) * np.linalg.norm(forward)
        angle = math.degrees(math.acos(float(np.clip(np.dot(toward, forward) / denom, -1, 1)))) if denom > 1e-9 else 180.
        ready = (cfg['distance_m'][0] <= distance <= cfg['distance_m'][1] and
                 abs(local[0]) <= cfg['half_width_m'] + cfg['lateral_margin_m'] and
                 angle <= cfg['heading_deg'])
        return {'ready': bool(ready), 'front_distance_m': distance,
                'lateral_offset_m': float(local[0]), 'heading_error_deg': angle}

    def inside(self, body=None):
        """Exact ellipsoid support function against convex cup cavity planes."""
        cfg = CONFIG['placement']; tol = cfg['geometry_tolerance_m']
        r_cup = self.d.xmat[self.tray].reshape(3,3).T
        bounds = list(self.floor_planes) + [(np.array([0.,0.,-1.]),-cfg['z_range_m'][0]),
                                          (np.array([0.,0.,1.]),cfg['z_range_m'][1])]
        normals = np.asarray([n for n,b in bounds]); offsets = np.asarray([b for n,b in bounds])
        rows = []
        for g in self.meats:
            center = r_cup @ (self.d.geom_xpos[g] - self.d.xpos[self.tray])
            axes = r_cup @ self.d.geom_xmat[g].reshape(3,3) @ np.diag(self.m.geom_size[g])
            excess = float(np.max(normals @ center + np.linalg.norm(normals @ axes, axis=1) - offsets))
            rows.append(dict(geom=self.geom_names[g],center_in_cup_m=center.tolist(),
                             max_boundary_excess_m=excess,inside=excess <= tol + 1e-12))
        self.geometry_details = rows
        return len(rows) == 3 and len(self.floor_planes) == 64 and all(r['inside'] for r in rows)

    def contacts(self):
        result = {'normals': {'left': [], 'right': []}, 'hand': False,
                  'skin': False, 'tray': False, 'elsewhere': False,
                  'meat_floor_support_N': 0., 'drop_contacts': [],
                  'bamboo_normal_N': {'left': 0., 'right': 0.},
                  'other_hand_normal_N': {'left': 0., 'right': 0.},
                  'bamboo_geoms': {'left': [], 'right': []},
                  'bamboo_surfaces': {'left': [], 'right': []}}
        for ci, contact in enumerate(self.d.contact):
            pair = list(map(int, contact.geom))
            if min(pair) < 0:
                continue
            bodies = [int(self.m.geom_bodyid[g]) for g in pair]
            if self.target not in bodies:
                continue
            ix = bodies.index(self.target)
            g, other_g, other_b = pair[ix], pair[1-ix], bodies[1-ix]
            force = np.zeros(6)
            if contact.efc_address >= 0:
                mujoco.mj_contactForce(self.m, self.d, ci, force)
            # Actual touching blocks release even with negligible solved load.
            touching = contact.dist <= 0 or force[0] > .0001
            is_hand = other_b in self.hands
            if is_hand and touching:
                result['hand'] = True
                result['skin'] |= g in self.meats
            hand_side = self.hand_sides.get(other_b)
            if hand_side and force[0] > 0:
                key = 'bamboo_normal_N' if g in self.bamboos else 'other_hand_normal_N'
                result[key][hand_side] += float(force[0])
                if g in self.bamboos and force[0] > .0001:
                    result['bamboo_geoms'][hand_side].append(other_g)
                    surface = self.finger(self.body_names[other_b])[1] or 'palm'
                    if surface not in result['bamboo_surfaces'][hand_side]:result['bamboo_surfaces'][hand_side].append(surface)
            if force[0] <= .0001:
                continue
            normal = np.asarray(contact.frame[:3]) * (1 if ix == 1 else -1)
            side, digit = self.finger(self.body_names[other_b])
            if self.body_names[other_b] in ('left_palm_link', 'right_palm_link'):
                side, digit = self.body_names[other_b].split('_', 1)[0], 'palm'
            if side and g in self.bamboos and force[0] > CONFIG['grasp']['min_normal_force_N']:
                result['normals'][side].append((digit, normal))
            surface = ('ground' if self.geom_names[other_g] in CONFIG['termination']['ground_geom_names'] else
                       'table' if self.geom_names[other_g] in CONFIG['termination']['table_geom_names'] else None)
            if surface:
                world_force = contact.frame.reshape(3,3).T @ force[:3] * (1 if ix == 1 else -1)
                if world_force[2] > CONFIG['termination']['drop_min_upward_force_N']:
                    result['drop_contacts'].append(dict(surface=surface, target_geom=self.geom_names[g],
                        support_geom=self.geom_names[other_g], upward_force_N=float(world_force[2])))
            if other_b == self.tray:
                result['tray'] = True
                up = self.d.xmat[self.tray].reshape(3, 3)[:, 2]
                if (self.geom_names[other_g] == 'paper_cup_inner_bottom' or self.geom_names[other_g].startswith('paper_cup_wall_')):
                    # World vertical component includes wall friction; rim-only suspension is excluded.
                    world = contact.frame.reshape(3,3).T @ force[:3] * (1 if ix == 1 else -1)
                    result['meat_floor_support_N'] += max(0., float(world[2]))
            elif not is_hand:
                result['elsewhere'] = True
        return result

    def _check_termination(self, contact, now):
        """Check actual body poses and loaded contacts before awarding any stage."""
        cfg = CONFIG['termination']
        torso_up = float(self.d.xmat[self.torso].reshape(3,3)[2,2])
        cup_up = float(self.d.xmat[self.tray].reshape(3,3)[2,2])
        pelvis_up = float(self.d.xmat[self.pelvis].reshape(3,3)[2,2])
        floor_ids = [i for i,n in enumerate(self.geom_names) if n in cfg['ground_geom_names']]
        ground_z = float(self.d.geom_xpos[floor_ids[0],2]) if floor_ids else 0.
        height = float(self.d.xpos[self.pelvis,2]) - ground_z
        details = dict(torso_tilt_deg=math.degrees(math.acos(float(np.clip(torso_up,-1,1)))),
            pelvis_ground_height_m=height, pelvis_up=pelvis_up,
            pelvis_tilt_deg=math.degrees(math.acos(float(np.clip(pelvis_up,-1,1)))),
            cup_tilt_deg=math.degrees(math.acos(float(np.clip(cup_up,-1,1)))),
            target_released=not contact['hand'], drop_contacts=deepcopy(contact.get('drop_contacts',[])))
        reasons = []
        if torso_up <= math.cos(math.radians(cfg['torso_tilt_deg'])) + 1e-12 or height < cfg['pelvis_min_ground_height_m'] or pelvis_up < cfg['pelvis_up_min']:
            reasons.append('robot_balance_lost')
        if not contact['hand']:
            for surface in ('ground','table'):
                if any(c['surface']==surface for c in details['drop_contacts']):
                    reasons.append('target_dropped_on_'+surface)
        if cup_up <= math.cos(math.radians(cfg['cup_tilt_deg'])) + 1e-12:
            reasons.append('target_container_toppled')
        self.termination_details = details
        if reasons:
            self.failure = reasons[0]
            self.failure_evidence = dict(reason=self.failure, all_reasons=reasons,
                sim_time=now, elapsed_s=now-self.started_at, evidence=deepcopy(details))
            self.details['termination'] = deepcopy(self.failure_evidence)
        return bool(reasons)

    def _near_previous_hand_contact(self):
        """A missing solver force is only tolerated while the same surfaces stay near."""
        distance = CONFIG['grasp']['contact_dropout_distance_m']
        return any(mujoco.mj_geomDistance(self.m, self.d, shaft, g, distance * 2, None) <= distance
                   for shaft in self.bamboos for g in self.hold_contact_geoms)

    def _support_hold(self, contact, now, dt, continuous):
        cfg = CONFIG['grasp']
        forces = contact['bamboo_normal_N']
        bamboo = sum(forces.values())
        other = sum(contact['other_hand_normal_N'].values())
        fraction = bamboo / (bamboo + other) if bamboo + other > 0 else 0.
        direct = bamboo > cfg['min_normal_force_N'] and fraction >= cfg['bamboo_force_fraction_min']
        side = (self.held_side if self.held_side and forces[self.held_side] > 0 else
                max(forces, key=forces.get)) if direct else None
        clear = self.completed[0] and not contact['elsewhere'] and not contact['tray']
        pending = False
        if direct and clear:
            elapsed_gap = now - self.last_confirmed_contact if self.last_confirmed_contact is not None else 0.
            if (self.hold_started is None or not continuous or
                    (not self.previous_direct_contact and elapsed_gap > cfg['contact_dropout_max_s'] + 1e-9)):
                self.hold_started = now
                self.lift_duration = self.hold_dropout_s = 0.
            elif self.previous_direct_contact:
                self.lift_duration += dt
            else:
                # The entire unconfirmed interval, including reacquisition, is excluded.
                self.hold_dropout_s += elapsed_gap
            self.last_confirmed_contact = now
            self.previous_direct_contact = True
            self.hold_contact_geoms = sorted(set(g for gs in contact['bamboo_geoms'].values() for g in gs))
        else:
            pending = bool(clear and continuous and self.hold_started is not None and
                other <= cfg['min_normal_force_N'] and
                now - self.last_confirmed_contact <= cfg['contact_dropout_max_s'] + 1e-9 and
                self._near_previous_hand_contact())
            self.previous_direct_contact = False
            if pending:
                side = self.held_side
            else:
                self.hold_started = self.last_confirmed_contact = None
                self.lift_duration = self.hold_dropout_s = 0.
                self.hold_contact_geoms = []
        self.held_side = side
        self.max_lift_duration = max(self.max_lift_duration, self.lift_duration)
        surfaces = sorted(set(s for values in contact['bamboo_surfaces'].values() for s in values))
        mode = ('contact_dropout_pending' if pending else 'palm_finger' if 'palm' in surfaces and len(surfaces)>1 else
                'finger_finger' if len(surfaces)>1 else 'single_surface_support') if direct or pending else None
        return dict(direct=bool(direct), pending=pending, side=side, surfaces=surfaces, mode=mode,
                    ready=bool(direct and clear), bamboo_normal_N=bamboo, other_hand_normal_N=other,
                    bamboo_force_fraction=fraction,
                    elapsed_s=now-self.hold_started if self.hold_started is not None else 0.,
                    pending_s=now-self.last_confirmed_contact if pending else 0.)

    def _duration(self, key, ready, now, continuous):
        if not ready:
            self.since[key] = None
            return 0.
        if not continuous or self.since[key] is None:
            self.since[key] = now
        return now - self.since[key]

    def _complete(self, index, now, evidence):
        if not self.completed[index]:
            self.completed[index] = True
            self.completed_at[index] = now - self.started_at
            self.events.append({'stage': index + 1, 'sim_time': now,
                                'elapsed_s': now - self.started_at, 'evidence': deepcopy(evidence)})

    def update(self):
        now = float(self.d.time)
        dt = now - self.last
        if not math.isfinite(now) or dt < 0:
            raise RuntimeError('Reset observer after resetting simulation; time must be finite')
        if dt == 0 or self.success or self.failure:
            return self.status()
        self.last = now
        if self.unavailable:
            return self.status()
        continuous = 0 < dt <= CONFIG['max_observation_gap_s'] + 1e-9
        contact = self.contacts()
        if self._check_termination(contact, now):
            return self.status()
        approach = self.approach()
        self.approach_duration = self._duration('approach', approach['ready'], now, continuous)
        if self.approach_duration + 1e-9 >= CONFIG['approach']['hold_s']:
            self._complete(0, now, approach)
        hold = self._support_hold(contact, now, dt, continuous)
        side = hold['side']
        grasp = hold['direct'] or hold['pending']
        if grasp:
            self.acquired = True
            self.grasped.add(self.target)
            self.held = self.target
        lift = float(self.d.xpos[self.target, 2] - self.baseline[self.target])
        # Height remains diagnostic only; actual hand grip and absence of external
        # support establish carrying, including a grasp below the initial position.
        lift_ready = hold['ready']
        inside = self.inside()
        supported = contact['meat_floor_support_N'] > CONFIG['placement']['min_support_force_N']
        released = not contact['hand']
        # Stage 3 has exactly three predicates. No speed, pose-change or dwell gate.
        self.placed = bool(inside and supported and released)
        self.details = dict(approach=approach, approach_duration_s=self.approach_duration,
            body=CONFIG['target'], hand=side, grasp_surfaces=hold['surfaces'], grasp_support_mode=hold['mode'],
            grasp_valid=bool(grasp), grasp_direct=hold['direct'], grasp_evidence=hold,
            hold_elapsed_s=hold['elapsed_s'], contact_dropout_pending_s=hold['pending_s'],
            contact_dropout_excluded_s=self.hold_dropout_s,
            lift_m=lift, lift_ready=bool(lift_ready),
            lift_duration_s=self.lift_duration, max_lift_duration_s=self.max_lift_duration,
            inside_tray=inside, meat_inside_tray=inside, meat_inside_cup=inside,
            meat_geometry=deepcopy(self.geometry_details), released=released,
            tray_support=bool(supported), cup_support=bool(supported), meat_floor_support_N=contact['meat_floor_support_N'],
            support=contact['elsewhere'], skin_contact=contact['skin'],
            grasp_observed=self.acquired, placement_ready=self.placed)
        if lift_ready and self.lift_duration + 1e-9 >= CONFIG['grasp']['hold_s']:
            self._complete(1, now, self.details)
            self.raised.add(self.target)
        self.lifted = self.completed[1]
        if self.completed[1] and self.placed:
            self._complete(2, now, self.details)
            self.success = True
        return self.status()

    def status(self):
        phases = [dict(id=f'ODEN-0{i+1}', name=name, complete=self.completed[i],
                       budget=CONFIG['stage_budgets'][i], completed_at_s=self.completed_at[i])
                  for i, name in enumerate(STAGE_NAMES)]
        return dict(task='ODEN', scoring_condition_version=VERSION, config_sha256=CONFIG_SHA256,
                    approached=self.completed[0], acquired=self.acquired, lifted=self.lifted,
                    placed=self.placed, success=self.success, failure=self.failure,
                    failure_evidence=deepcopy(self.failure_evidence), termination_details=deepcopy(self.termination_details),
                    phases=phases, events=deepcopy(self.events), details=deepcopy(self.details),
                    unavailable=list(self.unavailable),
                    completion_score=sum(p['budget'] for p in phases if p['complete']))
