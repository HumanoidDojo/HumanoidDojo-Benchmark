"""S02 three-stage, read-only physical observer. Never changes robot/prop state."""
from copy import deepcopy
import hashlib
import json
import math
import re

import mujoco
import numpy as np

VERSION = 's02_three_stage_early_termination_v8_20261202'
# Fixed before evaluation, in stage order: (difficulty, importance).
STAGE_RATINGS = ((1, 2), (3, 3), (2, 3))
STAGE_PRODUCTS = [difficulty * importance for difficulty, importance in STAGE_RATINGS]
CONFIG = {
    'version': VERSION, 'target': 'sausage_skewer_0',
    'approach': {'front_local_y_m': -.115, 'half_width_m': .189,
                 'distance_m': [.25, .80], 'lateral_margin_m': .20,
                 'heading_deg': 30., 'hold_s': .30},
    'grasp': {'min_normal_force_N': .005,
              'lift_m': None, 'check_lift_height': False, 'hold_s': .50, 'bamboo_only': True,
              'model': 'bamboo_primary_hand_contact', 'bamboo_force_fraction_min': .50,
              'contact_dropout_max_s': .010, 'contact_dropout_distance_m': .001,
              'dropout_time_counts': False},
    'placement': {'inner_half_xy_m': [.159, .124], 'z_range_m': [0., .075],
                  'geometry_tolerance_m': .020, 'footprint': 'convex_hull_of_floor_collision_geoms',
                  'min_support_force_N': .0001,
                  'support_normal_up_min': .5, 'meat_only': True,
                  'release_required': True, 'hold_s': 0.,
                  'check_velocity': False, 'check_orientation': False,
                  'check_placement_history': False},
    'termination': {'torso_tilt_deg': 60., 'pelvis_min_ground_height_m': .45,
                    'ground_geom': 'floor', 'table_geoms': ['table_surface', 'back_worktop',
                        'standing_table_top_-1', 'standing_table_top_1'],
                    'min_upward_force_N': .005, 'min_surface_normal_z': .5},
    'max_observation_gap_s': .05,
    'stage_ratings': [{'difficulty': d, 'importance': k} for d, k in STAGE_RATINGS],
    'stage_budgets': [100 * product / sum(STAGE_PRODUCTS) for product in STAGE_PRODUCTS],
}
CONFIG_SHA256 = hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()
STAGE_NAMES = ('走到烤肠机操作侧并面朝烤肠机',
               '夹住指定竹签、脱离外部支撑并连续保持0.5秒（无高度门槛）',
               '肉肠完整在锡纸盘内、盘底支撑且双手松开')


class GrillObserver:
    def __init__(self, m, d, candidates=('sausage_skewer_0',)):
        if tuple(candidates) != (CONFIG['target'],):
            raise ValueError('S02 scores only sausage_skewer_0')
        self.m, self.d = m, d
        self.ids = [m.body(CONFIG['target']).id]
        self.target = self.ids[0]
        self.tray = m.body('foil_tray').id
        self.grill = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'grill')
        self.pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'g1_pelvis')
        self.torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'g1_torso_link')
        self.meat = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'sausage_capsule_0')
        self.shaft = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'bamboo_shaft_0')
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
        cfg = CONFIG['termination']
        self.ground_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, cfg['ground_geom'])
        self.drop_surfaces = {g: 'table' for g, name in enumerate(self.geom_names) if name in cfg['table_geoms']}
        if self.ground_geom >= 0:
            self.drop_surfaces[self.ground_geom] = 'ground'
        self.floor_planes = self._floor_footprint()
        self.start()

    def _floor_footprint(self):
        """Convex floor outline in tray coordinates, including rounded corners."""
        points = []
        for g, name in enumerate(self.geom_names):
            if not name.startswith("foil_floor_") or self.m.geom_bodyid[g] != self.tray:
                continue
            kind = self.m.geom_type[g]
            if kind == mujoco.mjtGeom.mjGEOM_BOX:
                vertices = np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)]) * self.m.geom_size[g]
            elif kind == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = self.m.geom_dataid[g]
                start, count = self.m.mesh_vertadr[mesh], self.m.mesh_vertnum[mesh]
                vertices = self.m.mesh_vert[start:start+count]
            else:
                continue
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, self.m.geom_quat[g])
            local = vertices @ rotation.reshape(3,3).T + self.m.geom_pos[g]
            points.extend(map(tuple, local[:,:2]))
        points = sorted(set(points))
        if len(points) < 3:
            return []
        def cross(a,b,c):
            return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
        halves = []
        for sequence in (points, list(reversed(points))):
            half = []
            for point in sequence:
                while len(half) >= 2 and cross(half[-2],half[-1],point) <= 1e-12:
                    half.pop()
                half.append(point)
            halves.append(half[:-1])
        hull = halves[0] + halves[1]
        planes = []
        for i, point in enumerate(hull):
            edge = np.asarray(hull[(i+1)%len(hull)]) - point
            normal = np.array([edge[1],-edge[0]]) / np.linalg.norm(edge)
            planes.append((normal, float(np.dot(normal,point))))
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
        self.events = []
        self.details = {}
        self.unavailable = []
        for name, i in [('grill', self.grill), ('g1_pelvis', self.pelvis),
                        ('g1_torso_link', self.torso), ('sausage_capsule_0', self.meat),
                        ('bamboo_shaft_0', self.shaft)]:
            if i < 0:
                self.unavailable.append(name)
        if not self.floor_planes:
            self.unavailable.append('foil_floor collision footprint')
        if self.meat >= 0 and self.m.geom_type[self.meat] != mujoco.mjtGeom.mjGEOM_CAPSULE:
            self.unavailable.append('sausage_capsule_0 must be a capsule')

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
        """Entire meat capsule (including hemispheres), in the tray's frame.

        Bamboo is deliberately excluded. The floor collision footprint clips
        rounded corners as well as the configured inner bounds.
        """
        if self.meat < 0:
            return False
        cfg = CONFIG['placement']
        tray_rotation = self.d.xmat[self.tray].reshape(3, 3).T
        center = self.d.geom_xpos[self.meat]
        axis = self.d.geom_xmat[self.meat].reshape(3, 3)[:, 2]
        radius, half_length = self.m.geom_size[self.meat, :2]
        endpoints = np.array([tray_rotation @ (center + sign * half_length * axis - self.d.xpos[self.tray])
                              for sign in (-1, 1)])
        lower, upper = endpoints.min(axis=0) - radius, endpoints.max(axis=0) + radius
        tolerance = cfg['geometry_tolerance_m']
        half = np.asarray(cfg['inner_half_xy_m'])
        footprint_inside = bool(self.floor_planes) and all(
            np.max(endpoints[:,:2] @ normal) + radius <= offset + tolerance
            for normal, offset in self.floor_planes)
        return bool(footprint_inside and np.all(lower[:2] >= -half - tolerance) and
                    np.all(upper[:2] <= half + tolerance) and
                    lower[2] >= cfg['z_range_m'][0] - tolerance and
                    upper[2] <= cfg['z_range_m'][1] + tolerance)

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
                result['skin'] |= g == self.meat
            hand_side = self.hand_sides.get(other_b)
            if hand_side and force[0] > 0:
                key = 'bamboo_normal_N' if g == self.shaft else 'other_hand_normal_N'
                result[key][hand_side] += float(force[0])
                if g == self.shaft and force[0] > .0001:
                    result['bamboo_geoms'][hand_side].append(other_g)
                    surface = self.finger(self.body_names[other_b])[1] or 'palm'
                    if surface not in result['bamboo_surfaces'][hand_side]:result['bamboo_surfaces'][hand_side].append(surface)
            if force[0] <= .0001:
                continue
            normal = np.asarray(contact.frame[:3]) * (1 if ix == 1 else -1)
            side, digit = self.finger(self.body_names[other_b])
            if self.body_names[other_b] in ('left_palm_link', 'right_palm_link'):
                side, digit = self.body_names[other_b].split('_', 1)[0], 'palm'
            if side and g == self.shaft and force[0] > CONFIG['grasp']['min_normal_force_N']:
                result['normals'][side].append((digit, normal))
            surface = self.drop_surfaces.get(other_g)
            if surface and normal[2] >= CONFIG['termination']['min_surface_normal_z']:
                # The solver wrench acts on geom2 in the local contact frame.
                sign = 1 if ix == 1 else -1
                upward_force = float(contact.frame.reshape(3, 3)[:, 2] @ force[:3]) * sign
                if upward_force > CONFIG['termination']['min_upward_force_N']:
                    result['drop_contacts'].append(dict(surface=surface, target_geom=self.geom_names[g],
                        support_geom=self.geom_names[other_g], upward_force_N=upward_force))
            if other_b == self.tray:
                result['tray'] = True
                up = self.d.xmat[self.tray].reshape(3, 3)[:, 2]
                if (g == self.meat and self.geom_names[other_g].startswith('foil_floor_') and
                        float(np.dot(normal, up)) > CONFIG['placement']['support_normal_up_min']):
                    result['meat_floor_support_N'] += float(force[0] * np.dot(normal, up))
            elif not is_hand:
                result['elsewhere'] = True
        return result

    def _check_failure(self, contact, now):
        cfg = CONFIG['termination']
        up = float(self.d.xmat[self.torso].reshape(3, 3)[2, 2])
        ground_z = float(self.d.geom_xpos[self.ground_geom, 2]) if self.ground_geom >= 0 else 0.
        height = float(self.d.xpos[self.pelvis, 2]) - ground_z
        reasons = []
        if up <= math.cos(math.radians(cfg['torso_tilt_deg'])) + 1e-12 or height < cfg['pelvis_min_ground_height_m']:
            reasons.append('robot_balance_lost')

        contacts = contact['drop_contacts']
        if contacts and not contact['hand']:
            # A protruding shaft may rest on a table while the meat is correctly supported in the tray.
            supported_in_tray = contact['meat_floor_support_N'] > CONFIG['placement']['min_support_force_N'] and self.inside()
            for surface in ('ground', 'table'):
                if any(c['surface'] == surface and
                       not (surface == 'table' and supported_in_tray and c['target_geom'] == self.geom_names[self.shaft])
                       for c in contacts):
                    reasons.append('target_dropped_on_' + surface)
        if reasons:
            self.failure = reasons[0]
            self.failure_evidence = dict(reason=self.failure, all_reasons=reasons, sim_time=now,
                elapsed_s=now-self.started_at, torso_tilt_deg=math.degrees(math.acos(np.clip(up, -1., 1.))),
                pelvis_ground_height_m=height, target_released=not contact['hand'], drop_contacts=deepcopy(contacts))
        return bool(reasons)

    def _near_previous_hand_contact(self):
        """A missing solver force is only tolerated while the same surfaces stay near."""
        distance = CONFIG['grasp']['contact_dropout_distance_m']
        return any(mujoco.mj_geomDistance(self.m, self.d, self.shaft, g, distance * 2, None) <= distance
                   for g in self.hold_contact_geoms)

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
        contact = self.contacts()
        if self._check_failure(contact, now):
            return self.status()
        continuous = 0 < dt <= CONFIG['max_observation_gap_s'] + 1e-9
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
            inside_tray=inside, meat_inside_tray=inside, released=released,
            tray_support=bool(supported), meat_floor_support_N=contact['meat_floor_support_N'],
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
        phases = [dict(id=f'S02-0{i+1}', name=name, complete=self.completed[i],
                       **CONFIG['stage_ratings'][i], budget=CONFIG['stage_budgets'][i], completed_at_s=self.completed_at[i])
                  for i, name in enumerate(STAGE_NAMES)]
        return dict(task='S02', scoring_condition_version=VERSION, config_sha256=CONFIG_SHA256,
                    approached=self.completed[0], acquired=self.acquired, lifted=self.lifted,
                    placed=self.placed, success=self.success, failure=self.failure, failure_evidence=deepcopy(self.failure_evidence),
                    phases=phases, events=deepcopy(self.events), details=deepcopy(self.details),
                    unavailable=list(self.unavailable),
                    completion_score=sum(p['budget'] for p in phases if p['complete']))
