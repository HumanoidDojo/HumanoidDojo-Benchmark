"""Read-only task-bound quality telemetry, without controllers or renderers.

Reuse SceneScoringObserver's physics-step contact cache; geometry and stage
predicates remain its 20-Hz responsibility. No mj_forward/mj_step, controls,
model-array writes, full-scene bounds, or synthetic maximum scores occur here.
"""
from g1_scoring_copy import copy_evidence
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np

CONFIG_PATH = Path(__file__).resolve().parent/'configs/g1_motion_quality_tasks_20261125_i10_upper_edge_manual_finish.json'
SIDES = ('left', 'right')


_PORTABLE_ATOMIC = {str, int, float, bool, type(None)}


def _portable(value):
    if type(value) in _PORTABLE_ATOMIC:
        return value
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {k:_portable(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)): return [_portable(v) for v in value]
    return value


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def load_task_bindings(path=None):
    raw = Path(path or CONFIG_PATH).read_bytes()
    value = json.loads(raw)
    value['config_sha256'] = hashlib.sha256(raw).hexdigest()
    return value


def phase_bindings(task_id):
    """Versioned task/phase applicability and binding declarations."""
    return copy_evidence(load_task_bindings()['tasks'][task_id]['phases'])


def _hull(points):
    points = sorted(set(tuple(map(float, point[:2])) for point in points))
    if len(points) < 3:
        return [list(point) for point in points]
    def cross(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    lower, upper = [], []
    for sequence, target in ((points, lower), (reversed(points), upper)):
        for point in sequence:
            while len(target) >= 2 and cross(target[-2], target[-1], point) <= 0:
                target.pop()
            target.append(point)
    result = lower[:-1]+upper[:-1]
    return [list(point) for point in result]


class MotionQualityObserver:
    def __init__(self, env, scoring_observer, thresholds=None, epoch=None):
        self.env, self.scoring_observer = env, scoring_observer
        self.epoch = epoch
        self.thresholds = {'engagement_radius_m': .30, 'motion_speed_mps': .005,
            'joint_progress_rps': .015, 'rotation_progress_rps': .02,
            'flex_grasp_region_radius_m': .035, 'support_normal_z_min': .3}
        if thresholds:
            self.thresholds.update(thresholds.get('values', thresholds))
        self.started = False
        self.initial_state = None

    def start(self, epoch=None):
        if epoch is not None:
            self.epoch = epoch
        if not self.scoring_observer.started:
            self.scoring_observer.start()
        self.m, self.d = self.env.model, self.env.data
        if self.scoring_observer.m is not self.m or self.scoring_observer.d is not self.d:
            raise ValueError('Restart SceneScoringObserver after model/reset before quality observer')
        self.task_id = self.env.task['id']
        self.config = load_task_bindings()
        self.bindings = copy_evidence(self.config['tasks'][self.task_id]['phases'])
        self.rules = copy_evidence(self.scoring_observer.rules)
        if len(self.bindings) != len(self.rules):
            raise ValueError('Quality/task phase count mismatch')
        self.names = list(dict.fromkeys(self.scoring_observer.names))
        self.ids = {name: self.m.body(name).id for name in self.names}
        self.groups = {name: np.array(sorted(self.scoring_observer.groups.get(name, {bid})), dtype=int)
                       for name, bid in self.ids.items()}
        self.robot_ids = np.array(self.scoring_observer.robot_bodies, dtype=int)
        self._robot_body_ids = set(map(int, self.robot_ids))
        self._object_body_ids = {name: set(map(int, bodies)) for name, bodies in self.groups.items()}
        self.pelvis = self.scoring_observer.pelvis
        self.hand_ids, self.foot_ids = {}, {}
        for side in SIDES:
            self.hand_ids[side] = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY,
                                                 'g1_'+side+'_wrist_yaw_link')
            self.foot_ids[side] = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY,
                                                 'g1_'+side+'_ankle_roll_link')
        from g1_humanoidbench_bridge import BODY_NAMES, HAND_NAMES
        self.joint_names = ['g1_'+name for name in BODY_NAMES+HAND_NAMES]
        joints = np.array([mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, name)
                           for name in self.joint_names])
        if (joints < 0).any():
            raise ValueError('Quality observer requires named G1 motor joints')
        self.qa, self.va = self.m.jnt_qposadr[joints], self.m.jnt_dofadr[joints]
        from humanoidbench.deformable import flex_id
        self.flexes = {name: flex_id(self.m, name) for name in self.names}
        self._context, self._last_frame, self._contact_events = {}, None, []
        self._window, self._window_dt = {}, 0.
        self._window_incomplete = False
        self._previous_contact_keys = set()
        self._contact_group_cache = {}
        self._last_sample = None
        self._previous_points, self._anchors = {}, {}
        self._phase_history = {p['phase_id']: {'started': False, 'complete_latched': False,
            'attempt': 0, 'engaged': False} for p in self.bindings}
        self._velocity_cache = {}
        self._initial_pelvis_up = self.d.xmat[self.pelvis].reshape(3, 3)[:, 2].copy() if self.pelvis >= 0 else None
        self.started = True
        sample = self._sample_state()
        goals = {}
        for name, bid in self.ids.items():
            if not any(r.get('destination') == name for r in self.rules):
                continue
            body, movable = bid, False
            while body:
                movable |= bool(self.m.body_jntnum[body])
                body = int(self.m.body_parentid[body])
            goals[name] = {'position': self.d.xpos[bid].tolist(),
                'rotation': self.d.xmat[bid].reshape(3, 3).tolist(),
                'movable': movable, 'frame': 'object:'+name if movable else 'world'}
        layout_digest = hashlib.sha256()
        for field in ('body_pos','body_quat','geom_pos','geom_quat','geom_size','geom_contype','geom_conaffinity'):
            layout_digest.update(field.encode()+np.asarray(getattr(self.m, field)).tobytes())
        self.model_signature = _digest({'nq': int(self.m.nq), 'nv': int(self.m.nv),
            'names_sha256': hashlib.sha256(self.m.names).hexdigest(),
            'joint_names': self.joint_names, 'objects': self.names,
            'fixed_layout_sha256': layout_digest.hexdigest()})
        self.initial_state = {'schema_version': 1, 'task_id': self.task_id, 'scene': self.env.scene,
            'epoch': self.epoch, 'binding_sha256': self.config['config_sha256'],
            'model_signature': self.model_signature,
            'task_spec_sha256': _digest(_portable(self.env.task)),
            'goal_signature': _digest(_portable(self.env.task.get('goals', {}))),
            'robot': {'position': sample['robot']['pelvis_position'],
                      'rotation': sample['robot']['pelvis_rotation'], 'joint_names': self.joint_names,
                      'joint_positions': sample['robot']['joint_positions']},
            'objects': {name: {key: row[key] for key in ('position', 'rotation', 'soft_body')}
                        for name, row in sample['objects'].items()}, 'goals': goals}
        if getattr(self.scoring_observer, '_contact_visibility', None) is not None:
            self.initial_state['contact_information_scope'] = getattr(
                self.scoring_observer._contact_visibility, 'policy', 'camera_frusta_union')
        self.initial_state = _portable(self.initial_state)
        self.initial_state_sha256 = _digest(self.initial_state)
        return self

    def _body_velocity(self, body):
        if body not in self._velocity_cache:
            value = np.empty(6)
            mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_BODY, body, value, 0)
            self._velocity_cache[body] = value
        return self._velocity_cache[body]

    def _frame(self, body, point=None):
        point = self.d.xpos[body] if point is None else np.asarray(point)
        velocity = self._body_velocity(body)
        # mj_objectVelocity(BODY) translates at the inertial COM, not xpos.
        # Scalar 3D cross product avoids np.cross's generic axis machinery
        # for every body/contact frame in the 100 Hz measurement path.
        wx, wy, wz = velocity[:3]
        rx, ry, rz = point-self.d.xipos[body]
        linear = velocity[3:]+np.array([wy*rz-wz*ry, wz*rx-wx*rz, wx*ry-wy*rx])
        return dict(position=point.copy(), rotation=self.d.xmat[body].reshape(3, 3).copy(),
                    linear_velocity=linear, angular_velocity=velocity[:3].copy(), available=True)

    def _point_velocity(self, key, point):
        now = float(self.d.time)
        previous = self._previous_points.get(key)
        self._previous_points[key] = (now, np.asarray(point).copy())
        valid = previous is not None and now > previous[0]
        return ((np.asarray(point)-previous[1])/(now-previous[0]) if valid else None), valid

    def capture_step(self):
        """Reuse one already-computed contact frame, integrating physical dt."""
        if not self.started:
            self.start()
        frame = self.scoring_observer.quality_contact_frame(copy_frame=False)
        identity = (frame.get('sequence'), frame.get('sim_time'))
        if identity == self._last_frame or not frame.get('available'):
            return
        self._last_frame = identity
        self._contact_events = frame['contacts']
        dt = float(frame.get('dt_s', 0.))
        self._window_dt += dt
        self._window_incomplete |= bool(getattr(self.scoring_observer, '_contact_scope', {}).get('outside_camera_contacts_skipped'))
        current, step_forces = set(), {}
        for event in self._contact_events:
            for key, group in self._contact_groups(event):
                current.add(key)
                row = self._window.get(key)
                if row is None:
                    row = self._window[key] = {**group, 'normal_impulse_ns': 0.,
                        'peak_force_n': 0., 'onset_count': 0, 'physical_steps': 0}
                row['normal_impulse_ns'] += event['normal_force_n']*dt
                step_forces[key] = step_forces.get(key, 0.)+event['normal_force_n']
        for key in current:
            self._window[key]['physical_steps'] += 1
            self._window[key]['peak_force_n'] = max(self._window[key]['peak_force_n'], step_forces[key])
        for key in current-self._previous_contact_keys:
            self._window[key]['onset_count'] += 1
        self._previous_contact_keys = current

    def _contact_groups(self, event):
        # Body/object identities stay fixed until start() on the next model or
        # task. Cache their labels and window keys, not forces or contact state.
        names, objects = event['body_names'], event['object_ids']
        identity = (names[0], names[1], objects[0], objects[1])
        cached = self._contact_group_cache.get(identity)
        if cached is None:
            robot = [i for i, name in enumerate(names) if name.startswith('g1_')]
            foot = robot[0] if len(robot) == 1 and any(
                part in names[robot[0]] for part in ('ankle', 'foot')) else None
            cached = (foot, {})
            self._contact_group_cache[identity] = cached
        foot, variants = cached
        support = None
        if foot is not None:
            sign = 1 if foot == 1 else -1
            support = (sign*event['normal_world'][2] >= self.thresholds['support_normal_z_min']
                       and sign*event['force_on_second_world_n'][2] > 0)
        groups = variants.get(support)
        if groups is None:
            groups = tuple(('|'.join(str(group.get(k) or '') for k in
                ('object_id', 'robot_body', 'side', 'category')), group)
                for group in self._classify_contact(event))
            variants[support] = groups
        return groups

    def _classify_contact(self, event):
        names, objects = event['body_names'], event['object_ids']
        robot = [index for index, name in enumerate(names) if name.startswith('g1_')]
        if len(robot) == 2:
            return [dict(object_id=None, robot_body='/'.join(names), side=None, category='collision')]
        if len(robot) == 1:
            index = robot[0]; body = names[index]
            side = next((s for s in SIDES if body.startswith('g1_'+s+'_')), None)
            foot = 'ankle' in body or 'foot' in body
            sign = 1 if index == 1 else -1
            support = (foot and sign*event['normal_world'][2] >= self.thresholds['support_normal_z_min']
                       and sign*event['force_on_second_world_n'][2] > 0)
            category = ('foot_support' if support else 'task' if objects[1-index] else 'unexpected') if foot else (
                'hand_object' if objects[1-index] and any(p in body for p in ('hand','wrist','elbow','shoulder')) else 'unexpected')
            return [dict(object_id=objects[1-index], robot_body=body, side=side, category=category)]
        return [dict(object_id=name, robot_body=None, side=None, category='support')
                for name in dict.fromkeys(objects) if name is not None]

    def set_phase_context(self, observation):
        # R09 chooses one of the authored bottom-row boxes after acquisition.
        # Every candidate was measured from reset; only the phase binding moves.
        self.rules = copy_evidence(self.scoring_observer.rules)
        # Quality reads phase facts only. Keep those detached from the caller,
        # without copying unrelated collision/terminal evidence at every tick.
        self._context = {'phases': copy_evidence((observation or {}).get('phases', {}))}
        for pid, phase in self._context.get('phases', {}).items():
            if pid in self._phase_history:
                self._phase_history[pid]['complete_latched'] |= bool(phase.get('complete'))
    def _relative(self, frame, point, rotation, linear, angular, contact, available=True):
        delta = point-frame['position']; r = frame['rotation'].T
        if linear is None:
            relative_linear = None
        else:
            # These are always 3D physical vectors. The scalar cross product
            # avoids np.cross's generic axis/broadcast setup for every pair of
            # task-object frames in the 100 Hz sample.
            wx, wy, wz = frame['angular_velocity']
            dx, dy, dz = delta
            cross = np.array([wy*dz-wz*dy, wz*dx-wx*dz, wx*dy-wy*dx])
            relative_linear = (r@(linear-frame['linear_velocity']-cross)).tolist()
        return dict(position=(r@delta).tolist(), rotation=None if rotation is None else (r@rotation).tolist(),
            linear_velocity=relative_linear,
            angular_velocity=None if angular is None else (r@(angular-frame['angular_velocity'])).tolist(),
            contact=contact, available=bool(available), velocity_available=linear is not None)

    def _grasp_support(self, name, contact):
        """Solved contact facts only; establishing/re-establishing grasp is policy.

        ``sides`` includes arms, whereas ``hands`` is restricted to hand/wrist
        links. A foot, robot self contact, or the object's own subtree cannot
        become external support. Missing/currently stale frames remain unknown.
        """
        now = float(self.d.time)
        available = (self._last_frame is not None
                     and abs(float(self._last_frame[1])-now) <= 1e-9
                     and not getattr(self.scoring_observer, '_system_error', None)
                     and name not in getattr(self.scoring_observer, '_hidden_contact_objects', ()))
        own = self._object_body_ids[name]
        def external(body):
            body = int(body)
            return (0 <= body < self.m.nbody and body not in own
                    and body not in self._robot_body_ids
                    and not self.m.body(body).name.startswith('g1_'))
        support = sorted(int(body) for body in contact.get('support_bodies', ()) if external(body))
        upward = sorted(int(body) for body in contact.get('upward_load_bodies', ()) if external(body))
        arm_force = dict.fromkeys(SIDES, 0.)
        hand_force = dict.fromkeys(SIDES, 0.)
        for event in self._contact_events:
            for index, object_id in enumerate(event['object_ids']):
                if object_id != name:
                    continue
                other = event['body_names'][1-index]
                side = next((side for side in SIDES if other.startswith('g1_'+side+'_')), None)
                if side is None or not any(part in other for part in ('hand', 'wrist', 'palm', 'elbow', 'shoulder', 'forearm', 'upper_arm')):
                    continue
                force = float(event['normal_force_n'])
                arm_force[side] += force
                if any(part in other for part in ('hand', 'wrist', 'palm')):
                    hand_force[side] += force
        support_force = upward_force = 0.
        for row in contact.get('support_contacts', ()):
            body = int(row['body_id'])
            if not external(body):
                continue
            force_z = max(0., float(row['force_on_object_world_n'][2]))
            if body in upward:
                upward_force += force_z
            if body in support and float(row.get('normal_on_object_z', 0.)) >= self.scoring_observer.thresholds['support_normal_z_min']:
                support_force += force_z
        motion = 'flex' if self.flexes[name] >= 0 else 'fixed'
        free_root = None
        body = self.ids[name]
        while body and motion != 'flex':
            first, count = int(self.m.body_jntadr[body]), int(self.m.body_jntnum[body])
            kinds = self.m.jnt_type[first:first+count]
            if any(int(kind) == int(mujoco.mjtJoint.mjJNT_FREE) for kind in kinds):
                motion = 'free'
                free_root = body
                break
            if count:
                motion = 'articulated'
            body = int(self.m.body_parentid[body])
        arms = set(contact.get('sides', ()))
        hands = set(contact.get('hands', ()))
        mass = float(self.m.body_mass[self.groups[name]].sum())
        return dict(schema_version=1, available=bool(available),
            source='SceneScoringObserver.current_solved_contact_cache',
            arm_contact_sides=sorted(arms), hand_contact_sides=sorted(hands),
            handle_contact_sides=sorted(contact.get('handles', ())),
            arm_only_contact_sides=sorted(arms-hands),
            arm_normal_force_n=arm_force if available else None,
            hand_normal_force_n=hand_force if available else None,
            side_upward_load_n={side:float(contact.get('side_upward_load_n', {}).get(side, 0.)) for side in SIDES} if available else None,
            externally_supported=bool(support) if available else None,
            external_support_body_ids=support,
            external_support_body_names=[self.m.body(body).name for body in support],
            external_upward_load_body_ids=upward,
            external_upward_load_body_names=[self.m.body(body).name for body in upward],
            external_support_force_z_n=support_force if available else None,
            external_upward_load_force_z_n=upward_force if available else None,
            minimum_contact_force_n=float(self.scoring_observer.thresholds['contact_force_n']),
            support_normal_z_min=float(self.scoring_observer.thresholds['support_normal_z_min']),
            mass_kg=mass, weight_n=mass*float(np.linalg.norm(self.m.opt.gravity)),
            root_motion_type=motion, free_root_body_id=free_root,
            free_root_body_name=self.m.body(free_root).name if free_root is not None else None,
            independent_free_root=(free_root in own) if motion != 'flex' else None)

    def _sample_state(self):
        ensure_support = getattr(self.scoring_observer, '_ensure_support_contacts', None)
        if ensure_support is not None:
            ensure_support()
        self._velocity_cache = {}
        missing = []
        hands = {}
        for side, bid in self.hand_ids.items():
            if bid < 0:
                missing.append('hand:'+side)
                continue
            # Fixed palm-center point in the physical wrist frame; fingers are
            # separate motor channels and contact material points remain exact.
            point = self.d.xpos[bid]+self.d.xmat[bid].reshape(3, 3)@np.array([.075, 0., 0.])
            hands[side] = self._frame(bid, point)
        masses = self.m.body_mass[self.robot_ids]
        mass = float(masses.sum())
        com = (self.d.xipos[self.robot_ids]*masses[:, None]).sum(0)/mass if mass > 0 else None
        com_velocity = sum((self._body_velocity(int(b))[3:]*w for b, w in zip(self.robot_ids, masses)), np.zeros(3))/mass if mass > 0 else None
        feet, support_points = {}, []
        for side, bid in self.foot_ids.items():
            if bid < 0:
                feet[side] = dict(available=False, support_contact=None, slip_speed_mps=None)
                missing.append('foot:'+side)
                continue
            frame = self._frame(bid)
            points, loads, slips = [], [], []
            for event in self._contact_events:
                for index, body in enumerate(event['body_names']):
                    if not body.startswith('g1_'+side+'_') or not ('foot' in body or 'ankle' in body):
                        continue
                    other = 1-index
                    if event['body_names'][other].startswith('g1_'):
                        continue
                    force = np.asarray(event['force_on_second_world_n'])*(1 if index == 1 else -1)
                    normal = np.asarray(event['normal_world'])*(1 if index == 1 else -1)
                    if force[2] <= 0 or normal[2] < self.thresholds['support_normal_z_min']:
                        continue
                    point = np.asarray(event['position']); points.append(point.tolist()); loads.append(float(force[2]))
                    foot_point = self._frame(event['body_ids'][index], point)
                    foreign = event['body_ids'][other]
                    relative = foot_point['linear_velocity']-(self._frame(foreign, point)['linear_velocity'] if foreign >= 0 else 0.)
                    normal /= max(np.linalg.norm(normal), 1e-12)
                    slips.append(float(np.linalg.norm(relative-normal*(relative@normal))))
            support_points.extend(points)
            feet[side] = {**frame, 'support_contact': bool(points), 'support_force_n': sum(loads),
                'support_points': points, 'slip_speed_mps': max(slips) if slips else None,
                'available': self._last_frame is not None}
            if side in getattr(self.scoring_observer, '_hidden_contact_feet', ()):
                feet[side].update(available=False, support_contact=None, slip_speed_mps=None)
        robot = dict(joint_names=self.joint_names, joint_positions=self.d.qpos[self.qa].tolist(),
            joint_velocities=self.d.qvel[self.va].tolist(), com_position=com, com_velocity=com_velocity,
            pelvis_position=self.d.xpos[self.pelvis].copy() if self.pelvis >= 0 else None,
            pelvis_rotation=self.d.xmat[self.pelvis].reshape(3, 3).copy() if self.pelvis >= 0 else None,
            pelvis_up=self.d.xmat[self.pelvis].reshape(3, 3)[:, 2].copy() if self.pelvis >= 0 else None,
            nominal_pelvis_up=self._initial_pelvis_up, hands=hands, feet=feet,
            support_points_xy=[p[:2] for p in support_points], support_polygon_xy=_hull(support_points))
        if getattr(self.scoring_observer, '_hidden_contact_feet', ()):
            robot['support_points_xy'] = robot['support_polygon_xy'] = None
        objects = {}
        for name, bid in self.ids.items():
            flex = self.flexes[name]
            if flex >= 0:
                start, count = int(self.m.flex_vertadr[flex]), int(self.m.flex_vertnum[flex])
                vertices = self.d.flexvert_xpos[start:start+count]
                point = vertices.mean(0)
                linear, valid = self._point_velocity((name, 'centroid'), point)
                rotation = angular = None
                soft, centroid_source = True, 'actual_flex_vertex_centroid'
            else:
                bodies = self.groups[name]; weights = self.m.body_mass[bodies]
                mass = float(weights.sum())
                point = ((self.d.xipos[bodies]*weights[:, None]).sum(0)/mass if mass > 0 else self.d.xpos[bid].copy())
                linear = (sum((self._body_velocity(int(b))[3:]*w for b, w in zip(bodies, weights)), np.zeros(3))/mass
                          if mass > 0 else self._frame(bid, point)['linear_velocity'])
                frame = self._frame(bid, point)
                rotation, angular, valid = frame['rotation'], frame['angular_velocity'], True
                soft, centroid_source = False, 'physical_subtree_mass_centroid'
            contact = self.scoring_observer._contact_snapshot.get(name, {})
            relations = {}
            for side, frame in hands.items():
                touched = side in contact.get('sides', ())
                key = (name, side)
                if key not in self._anchors:
                    # Only the first matching contact establishes an anchor.
                    # Existing material anchors survive release and regrasp.
                    event = next((event for event in self._contact_events
                        if name in event['object_ids'] and any(n.startswith('g1_'+side+'_') and
                            any(k in n for k in ('hand','wrist','elbow','shoulder')) for n in event['body_names'])), None)
                    if event is not None:
                        at = np.asarray(event['position'])
                        if flex >= 0:
                            distances = np.linalg.norm(vertices-at, axis=1)
                            indices = np.flatnonzero(distances <= distances.min()+self.thresholds['flex_grasp_region_radius_m'])
                            self._anchors[key] = ('flex', indices)
                        else:
                            index = event['object_ids'].index(name)
                            body = event['body_ids'][index]
                            if body >= 0:
                                local = self.d.xmat[body].reshape(3, 3).T@(at-self.d.xpos[body])
                                self._anchors[key] = ('body', body, local)
                anchor = self._anchors.get(key)
                if anchor is None:
                    relations[side] = dict(available=False, contact=touched,
                        reason='no established material grasp region; approach is not slip')
                    continue
                if anchor[0] == 'flex':
                    at = vertices[anchor[1]].mean(0)
                    anchor_velocity, available = self._point_velocity((name, side), at)
                    anchor_rotation = anchor_angular = None
                    anchor_source = 'contact_material_flex_region'
                else:
                    body, local = anchor[1:]
                    at = self.d.xpos[body]+self.d.xmat[body].reshape(3, 3)@local
                    anchor_frame = self._frame(body, at)
                    anchor_velocity, anchor_rotation, anchor_angular = (anchor_frame[k] for k in ('linear_velocity','rotation','angular_velocity'))
                    available, anchor_source = True, 'contact_material_body_point'
                relations[side] = self._relative(frame, at, anchor_rotation, anchor_velocity, anchor_angular, touched, available)
                relations[side]['grasp_region_source'] = anchor_source
            # Actual destination/container frames remain separate from hands.
            for other, other_bid in self.ids.items():
                if other == name:
                    continue
                relations[other] = self._relative(self._frame(other_bid), point, rotation, linear, angular,
                    other in contact.get('others', ()), valid)
            parent = int(self.m.body_parentid[bid])
            relations['articulation_parent'] = self._relative(self._frame(parent), point, rotation, linear, angular, None, valid)
            joint_values, joint_speeds = {}, {}
            for body in self.groups[name]:
                first, count = int(self.m.body_jntadr[body]), int(self.m.body_jntnum[body])
                for joint in range(first, first+count):
                    if int(self.m.jnt_type[joint]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                        joint_values[self.m.joint(joint).name] = float(self.d.qpos[self.m.jnt_qposadr[joint]])
                        joint_speeds[self.m.joint(joint).name] = float(self.d.qvel[self.m.jnt_dofadr[joint]])
            objects[name] = dict(position=point, rotation=rotation, linear_velocity=linear,
                angular_velocity=angular, available=True, velocity_available=valid,
                soft_body=soft, centroid_source=centroid_source, relative_to=relations,
                contacted_hands=sorted(contact.get('sides', ())),
                grasp_support=self._grasp_support(name, contact),
                articulation={'joint_positions': joint_values, 'joint_velocities': joint_speeds})
            if name in getattr(self.scoring_observer, '_hidden_contact_objects', ()):
                for relation in relations.values():
                    relation['contact'] = None
        return dict(robot=robot, objects=objects, unavailable=missing)

    def _phases(self, state):
        provisional = (bool(getattr(self.scoring_observer, 'object_candidates', ()))
                       and self.scoring_observer.selected_object is None)
        if provisional:
            # Before a successful acquisition identifies the chosen box, follow
            # actual hand contact (then grasp evidence / nearest approach).
            # This changes quality descriptors only, never scoring completion.
            # All candidates already have reset states and material anchors.
            hands = state['robot']['hands']
            def priority(name):
                contact = self.scoring_observer._contact_snapshot.get(name, {})
                position = state['objects'][name]['position']
                distance = min((np.linalg.norm(hand['position']-position)
                                for hand in hands.values()), default=float('inf'))
                return (bool(contact.get('hands')),
                        self.scoring_observer._candidate_grasp_durations[name], -distance)
            name = max(self.scoring_observer.object_candidates, key=priority)
            self.rules = [dict(rule, object=name) for rule in self.scoring_observer.rules]
        result = []
        if self.task_id == 'R10':
            # Keep the two independent box branches aligned with scoring.
            self.rules = copy_evidence(self.scoring_observer.rules)
        for index, (binding, rule) in enumerate(zip(self.bindings, self.rules)):
            pid, name, kind = binding['phase_id'], rule['object'], rule['kind']
            observed = self._context.get('phases', {}).get(pid, {})
            evidence = observed.get('evidence', {})
            history = self._phase_history[pid]
            obj = state['objects'].get(name, {})
            contact = self.scoring_observer._contact_snapshot.get(name, {})
            sides = sorted(contact.get('sides', ()))
            moving = obj.get('linear_velocity') is not None and np.linalg.norm(obj['linear_velocity']) > self.thresholds['motion_speed_mps']
            reaching = False
            if obj.get('position') is not None:
                for hand in state['robot']['hands'].values():
                    distance = np.linalg.norm(hand['position']-obj['position'])
                    if distance > self.thresholds['engagement_radius_m'] or np.linalg.norm(hand['linear_velocity']) <= self.thresholds['motion_speed_mps']:
                        continue
                    parallel_objects = [self.rules[j]['object'] for j, b in enumerate(self.bindings)
                        if b['phase_id'] in self.config['tasks'][self.task_id]['parallel_object_phases']]
                    nearest = min(parallel_objects, key=lambda n:np.linalg.norm(hand['position']-state['objects'][n]['position'])) if parallel_objects else name
                    reaching |= nearest == name
            engaged = bool(sides or evidence.get('current') or moving or reaching)
            if engaged and not history['engaged']:
                history['attempt'] += 1
            history['engaged'] = engaged
            # Separate every object even when the atlas permits arbitrary order.
            previous = [self.bindings[j]['phase_id'] for j in range(index) if self.rules[j]['object'] == name]
            prerequisite = not previous or self._phase_history[previous[-1]]['complete_latched']
            arrival_transport = self.task_id == 'I09' and kind == 'park' and bool(rule.get('arrival_only'))
            if arrival_transport:
                # Arrival and push_enter complete together. Measure the loaded
                # approach, before arrival freezes execution, rather than wait
                # for push_enter to finish and leave an empty quality window.
                cargo = tuple(rule.get('cargo', ()))
                load_phases = [self.bindings[j]['phase_id'] for j in range(index)
                    if self.rules[j]['kind'] == 'place' and
                    (self.rules[j]['object'], self.rules[j].get('destination'),
                     self.rules[j].get('mode')) == cargo]
                prerequisite = bool(load_phases) and all(
                    self._phase_history[p]['complete_latched'] for p in load_phases)
            if self.task_id in ('R10', 'I10'):
                prerequisite &= all(self._phase_history[f'{self.task_id}-{j+1:02d}']['complete_latched']
                                    for j in rule.get('after', ()))
            parallel = pid in self.config['tasks'][self.task_id]['parallel_object_phases']
            single_initial = index == 0 and not parallel
            if (prerequisite and (engaged or single_initial)) or observed.get('complete'):
                history['started'] = True
            complete = bool(observed.get('complete'))
            active = history['started'] and not complete
            current = bool(evidence.get('current'))
            legal = bool(current and float(evidence.get('hold_seconds', 0.)) < float(evidence.get('required_hold_seconds', 0.)))
            released_later = any(self.rules[j]['object'] == name and self.rules[j]['kind'] in ('place','upright_release','magnet')
                and self._context.get('phases', {}).get(self.bindings[j]['phase_id'], {}).get('evidence', {}).get('current')
                for j in range(index+1, len(self.rules)))
            if self.task_id == 'R10' and index < 2 and self.scoring_observer._r10_cart.legal_arrival:
                # Releasing the push bar after proven arrival is planned;
                # the cart has no stopping or dwell requirement.
                released_later = True
            completed_release = any(self.rules[j]['object'] == name
                and self.rules[j]['kind'] in ('place', 'upright_release', 'magnet')
                and self._phase_history[self.bindings[j]['phase_id']]['complete_latched']
                for j in range(index, len(self.rules)))
            planned_release = bool(released_later or completed_release
                                   or kind in ('place', 'upright_release', 'magnet') and current)
            maintained = bool(binding['maintain_contact'] and not released_later)
            established = [s for s in SIDES if (name, s) in self._anchors]
            frames = (list(SIDES) if set(established)==set(SIDES) else []) if rule.get('hand') == 'both' else established
            if released_later:
                frames = []
            if kind in ('place','upright_release','magnet') and not sides and current:
                frames = [rule['destination']] if rule.get('destination') else ['articulation_parent']
            if kind in ('cross','cross_stable','pedal','pedal_release'):
                frames = []
            relationships = [dict(object_id=name, frame=frame, maintain_contact=maintained,
                                  active=True) for frame in frames]
            def established_placement(item, destination):
                return any(r['object'] == item and r.get('destination') == destination and r['kind'] == 'place'
                    and (self._phase_history[self.bindings[j]['phase_id']]['complete_latched'] or
                         self._context.get('phases',{}).get(self.bindings[j]['phase_id'],{}).get('evidence',{}).get('current'))
                    for j,r in enumerate(self.rules))
            if rule.get('contents'):
                container = self.scoring_observer.objects[1 if self.task_id=='H09' else 3]
                for item in rule['contents']:
                    if established_placement(item, container):
                        relationships.append(dict(object_id=item, frame=container, maintain_contact=False, active=True))
            if rule.get('cargo'):
                cargo, cart, _ = rule['cargo']
                if established_placement(cargo,cart):
                    relationships.append(dict(object_id=cargo,frame=cart,maintain_contact=False,active=True))
            hands = state['robot']['hands']
            points = {}
            if kind in ('contact','handle','acquire','open','open_any','push_contact','door_contact','door_open'):
                nearest_side = min(hands, key=lambda s:np.linalg.norm(hands[s]['position']-obj['position'])) if hands and obj else None
                selected = list(SIDES) if rule.get('hand') == 'both' else (sides or ([nearest_side] if nearest_side else []))
                for side in selected:
                    if side in hands:
                        points[side] = {key: hands[side][key] for key in ('position','rotation')}
            elif kind in ('cross','cross_stable'):
                points['pelvis'] = {'position':state['robot']['pelvis_position'],'rotation':state['robot']['pelvis_rotation']}
            elif obj:
                points['object'] = {'position':obj['position'],'rotation':obj['rotation']}
            point = next(iter(points.values()), None)
            velocities = state['robot']['joint_velocities']
            progress_sides = [s for s in SIDES if s in points] or established
            joint_progress = kind not in ('cross','cross_stable','pedal','pedal_release') and any(
                abs(v) >= self.thresholds['joint_progress_rps'] for side in progress_sides
                for v in velocities[29:36] if side=='left')
            joint_progress |= kind not in ('cross','cross_stable','pedal','pedal_release') and 'right' in progress_sides and any(
                abs(v) >= self.thresholds['joint_progress_rps'] for v in velocities[36:43])
            angular = obj.get('angular_velocity')
            progress = bool(joint_progress or (angular is not None and np.linalg.norm(angular) > self.thresholds['rotation_progress_rps'])
                or any(abs(v) > self.thresholds['joint_progress_rps'] for v in obj.get('articulation',{}).get('joint_velocities',{}).values()))
            mode = ('bending' if self.task_id in ('H07','O09','R06','R09') and kind in ('contact','handle','acquire','open','door_contact','door_open')
                    else 'dynamic' if arrival_transport or kind in ('above','near','push_enter','cross') else 'quasi_static')
            expected = ['hand_object','handle','grasp','support','foot_support','task','push','wipe']
            row = dict(phase_id=pid, object_id=name, destination_id=rule.get('destination'), kind=kind,
                active=bool(active), monitor=bool(history['started'] or history['complete_latched']),
                attempt=history['attempt'], complete=complete, completion_latched=history['complete_latched'],
                current=current, available=observed.get('available', False), legal_hold=legal,
                required_hold_s=evidence.get('required_hold_seconds'), hold_seconds=evidence.get('hold_seconds'),
                relationship_frames=frames, relation_frames=frames, maintain_contact=maintained,
                relations=relationships, legal_release=bool(released_later),
                holding_expected=bool(maintained and (active or history['complete_latched']) and not planned_release),
                planned_release=planned_release,
                relationship_expected=bool(relationships),
                task_points=points, task_point=point, task_frame='world',
                effective_progress=progress, balance_mode=mode,
                nominal_pelvis_up=None if mode=='bending' else self._initial_pelvis_up,
                posture_reference_calibrated=False,
                expected_contact_categories=expected,
                hand_requirement=binding['hand_requirement'], expected_object_ids=[name],
                contents=list(rule.get('contents', ())), cargo=list(rule.get('cargo', ())))
            if arrival_transport:
                row['quality_window'] = dict(start_after_phases=load_phases,
                    activation='loaded cart engagement through arrival',
                    completion_adds_no_wait=True)
            if getattr(self.scoring_observer, 'object_candidates', ()):
                row['object_binding_provisional'] = provisional
            if self._last_sample is None:
                row['applicability'] = copy_evidence(binding['metric_applicability'])
                row['binding'] = copy_evidence(binding)
            result.append(row)
        return result

    def sample(self, *, copy_output=True):
        """Return a detached sample by default.

        Internal readers may borrow an immutable snapshot with copy_output=False.
        Later captures replace cached output and never mutate that snapshot.
        """
        if not self.started:
            self.start()
        if self.env.model is not self.m or self.env.data is not self.d:
            raise ValueError('Quality model changed; call start after reset/recompile')
        now = float(self.d.time)
        if not math.isfinite(now) or not all(np.isfinite(a).all() for a in (self.d.qpos, self.d.qvel)):
            raise ValueError('Nonfinite quality state')
        if self._last_sample is not None and now < self._last_sample:
            raise ValueError('Quality time moved backwards; start a fresh epoch')
        # Duplicate reads must not consume impulse windows or finite differences.
        if self._last_sample == now:
            return copy_evidence(self._last_output) if copy_output else self._last_output
        state = self._sample_state()
        contacts = dict(available=self._last_frame is not None and not self._window_incomplete, dt_s=self._window_dt,
            # _portable below detaches the entire output before the window is
            # replaced; a preliminary recursive copy would duplicate that work.
            groups=self._window, source='SceneScoringObserver.physics_step_cache',
            force_threshold_n=self.scoring_observer.thresholds['contact_force_n'])
        if getattr(self.scoring_observer, '_contact_visibility', None) is not None:
            contacts['information_scope'] = dict(self.scoring_observer._contact_scope)
        output = dict(schema_version=1, task_id=self.task_id, scene=self.env.scene, epoch=self.epoch,
            sim_time=now, binding_sha256=self.config['config_sha256'], model_signature=self.model_signature,
            initial_state_sha256=self.initial_state_sha256,
            robot=state['robot'], objects=state['objects'], contacts=contacts,
            phases=self._phases(state), goals=self.initial_state['goals'], unavailable=state['unavailable'])
        if self._last_sample is None:
            output['initial_state'] = copy_evidence(self.initial_state)
        output = _portable(output)
        self._window, self._window_dt = {}, 0.
        self._window_incomplete = False
        self._last_sample, self._last_output = now, output
        return copy_evidence(output) if copy_output else output
