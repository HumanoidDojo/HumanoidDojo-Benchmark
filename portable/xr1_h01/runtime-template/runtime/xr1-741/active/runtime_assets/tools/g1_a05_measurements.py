"""Read-only measurements of the native RoboCasa A05 model.

begin_substep runs after position/velocity kinematics and before integration;
end_substep pairs those kinematics with that substep's solved contacts. It
never calls forward() or changes simulation state, controls or model arrays.
"""
import time

import mujoco
import numpy as np


class A05Measurements:
    def __init__(self, model, data, controller, config):
        self.model, self.data, self.controller, self.config = model, data, controller, config
        self.toy = model.body('task_toy').id
        if np.any(model.body_parentid == self.toy):
            raise ValueError('Extend A05 measurements before changing the toy to a multibody object')
        self.bed = model.body('right_bed').id
        self.desk = model.geom('right_desk_top_collision').id
        if model.geom_type[self.desk] != mujoco.mjtGeom.mjGEOM_BOX or model.nflex:
            raise ValueError('A05 benchmark requires the rigid apartment and box tabletop')
        names = [model.geom(i).name or '' for i in range(model.ngeom)]
        collidable = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        self.toy_geoms = np.flatnonzero((model.geom_bodyid == self.toy) & collidable)
        if not len(self.toy_geoms):
            raise ValueError('A05 toy has no collision geometry')
        if not all(model.geom_type[g] in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_SPHERE)
                   for g in self.toy_geoms):
            raise ValueError('Implement exact bounds for changed toy collision geometry first')
        self.toy_sizes = model.geom_size[self.toy_geoms].copy()
        self.toy_spheres = model.geom_type[self.toy_geoms] == mujoco.mjtGeom.mjGEOM_SPHERE
        self.is_toy = np.r_[np.isin(np.arange(model.ngeom), self.toy_geoms), False]
        self.is_robot = np.r_[np.array([n.startswith(('robot0_', 'gripper0_')) for n in names]), False]
        self.hand_geoms = {}
        self.hand_body = {}
        self.hand_side = np.full(model.ngeom + 1, -1, dtype=int)
        self.is_floor = np.r_[np.array([n.endswith('floor_collision') or
            (n.startswith('tile_') and n.endswith('_collision')) for n in names]), False]
        self.is_foot = np.r_[np.array(['ankle_roll_link_collision_' in n and n.startswith('robot0_')
                                     for n in names]), False]
        for index, side in enumerate(('left', 'right')):
            geoms = [g for g, name in enumerate(names)
                     if f'{side}_hand_' in name and collidable[g] and self.is_robot[g]]
            self.hand_geoms[side] = geoms
            self.hand_body[side] = model.body(f'gripper0_{side}_{side}_hand_palm_link').id
            self.hand_side[geoms] = index
        if any(not geoms for geoms in self.hand_geoms.values()):
            raise ValueError('A05 benchmark cannot resolve both native Dex3 collision sets')
        self.distance_pairs = np.array([(h, int(t)) for geoms in self.hand_geoms.values()
                                        for h in geoms for t in self.toy_geoms], dtype=int)
        self.hand_sites = {side: model.site(f'gripper0_{side}_grip_site').id for side in self.hand_geoms}
        self.root = controller.balance.root
        self.robot_joints = np.array([j for j in range(model.njnt)
            if (model.joint(j).name or '').startswith(('robot0_', 'gripper0_'))
            and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and model.jnt_limited[j]], dtype=int)
        self.qadr = model.jnt_qposadr[self.robot_joints]
        self.vadr = model.jnt_dofadr[self.robot_joints]
        self.joint_limits = model.jnt_range[self.robot_joints].copy()
        self.joint_spans = np.maximum(self.joint_limits[:,1]-self.joint_limits[:,0],1e-6)
        self.limit_low = self.joint_limits[:,0]+.01*self.joint_spans
        self.limit_high = self.joint_limits[:,1]-.01*self.joint_spans
        self.shoulder_ids = {side:mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,
                             f'robot0_{side}_shoulder_pitch_link') for side in self.hand_sites}
        self.jacp, self.jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        self.wrench = np.zeros(6)
        self.weight = float(model.body_mass[self.toy] * np.linalg.norm(model.opt.gravity))
        self.last_time = None
        self.previous_hand_v = {}
        self.previous_joint_v = None
        self.active_hand = None
        self.relative_origin = self.previous_relative = None
        self.unsupported_time = 0.
        self.latest = None
        self.pending = False
        self.timings = {'count': 0, 'total_s': 0., 'max_s': 0.}

    def _velocity(self, body, point=None):
        if point is None:
            mujoco.mj_jacBodyCom(self.model, self.data, self.jacp, self.jacr, body)
        else:
            mujoco.mj_jac(self.model, self.data, self.jacp, self.jacr, point, body)
        return self.jacp @ self.data.qvel, self.jacr @ self.data.qvel

    def begin_substep(self):
        self._started = time.perf_counter()
        m, d = self.model, self.data
        self.sample_time = float(d.time)
        self.dt = float(m.opt.timestep)
        self.com = d.xipos[self.toy].copy()
        self.linear, self.angular = self._velocity(self.toy)
        self.linear, self.angular = self.linear.copy(), self.angular.copy()
        self.root_position = d.xpos[self.root].copy()
        state = self.controller.balance.state()
        self.rpy = np.asarray(state['rpy']).copy()
        self.root_w = self._velocity(self.root)[1].copy()
        self.joint_position = d.qpos[self.qadr].copy()
        self.joint_velocity = d.qvel[self.vadr].copy()
        self.hand_positions, self.hand_rotations, self.hand_velocities = {}, {}, {}
        for side, site in self.hand_sites.items():
            self.hand_positions[side] = d.site_xpos[site].copy()
            self.hand_rotations[side] = d.site_xmat[site].reshape(3, 3).copy()
            self.hand_velocities[side] = self._velocity(self.hand_body[side], d.site_xpos[site])[0].copy()
        self.pre_qvel = d.qvel.copy()
        self.pending = True
        self._pre_cost = time.perf_counter()-self._started

    def _bounds(self):
        m, d = self.model, self.data
        rotation = d.geom_xmat[self.desk].reshape(3, 3)
        center = d.geom_xpos[self.desk]
        # Exact bounds for every collision shape in one batch. Spheres have
        # rotation-independent radii; boxes retain the original |R|*halfsize.
        positions = (d.geom_xpos[self.toy_geoms]-center) @ rotation
        rotations = rotation.T @ d.geom_xmat[self.toy_geoms].reshape(-1,3,3)
        radii = (np.abs(rotations) @ self.toy_sizes[...,None])[...,0]
        radii[self.toy_spheres] = self.toy_sizes[self.toy_spheres,:1]
        low, high = (positions-radii).min(axis=0), (positions+radii).max(axis=0)
        half = m.geom_size[self.desk]
        clearance = float(min(low[0]+half[0],low[1]+half[1],half[0]-high[0],half[1]-high[1]))
        com = rotation.T @ (self.com-center)
        # Keep the original edge/whole-shape measurements for audit. v1.2
        # placement gates use real tabletop support, not inside_desk.
        return {'desk_edge_clearance_m': clearance,
                'inside_desk': bool(clearance >= self.config['desk_edge_margin_m']),
                'over_desk': bool(np.all(np.abs(com[:2]) <= half[:2]) and
                                  low[2] >= half[2]-self.config['surface_tolerance_m']),
                'toy_bottom_above_desk_m': float(low[2]-half[2])}

    def _hand_distance(self):
        minimum = 1.0
        a, b = self.distance_pairs.T
        lower = (np.linalg.norm(self.data.geom_xpos[a]-self.data.geom_xpos[b], axis=1)
                 -self.model.geom_rbound[a]-self.model.geom_rbound[b])
        for index in np.argsort(lower):
            if lower[index] >= minimum:
                break
            hand, toy = map(int, self.distance_pairs[index])
            value = mujoco.mj_geomDistance(self.model, self.data, hand, toy, minimum, None)
            minimum = min(minimum, float(value))
        return minimum

    def end_substep(self):
        if not self.pending:
            return None
        self.pending = False
        finished_started = time.perf_counter()
        m, d, cfg = self.model, self.data, self.config
        end = float(d.time)
        if end <= self.sample_time:
            return None
        dt = end-self.sample_time
        hand_contacts = [False, False]
        support_force = bed_force = desk_force = 0.
        robot_contact = floor_contact = False
        foot_slip = penetration = 0.
        supported_feet = set()
        pairs = d.contact.geom
        relevant = np.flatnonzero((d.contact.efc_address >= 0) & (
            np.any(self.is_toy[pairs], axis=1) | np.any(self.is_foot[pairs], axis=1) |
            (np.any(self.is_robot[pairs], axis=1) & ~np.all(self.is_robot[pairs], axis=1))))
        desk_rotation = d.geom_xmat[self.desk].reshape(3, 3)
        for index in relevant:
            contact = d.contact[int(index)]
            a, b = map(int, contact.geom)
            if min(a, b) < 0:
                continue
            mujoco.mj_contactForce(m, d, int(index), self.wrench)
            if self.wrench[0] <= cfg['contact_numerical_epsilon_N']:
                continue
            if self.is_toy[a] or self.is_toy[b]:
                world = contact.frame.reshape(3, 3).T @ self.wrench[:3]
                toy_side = 0 if self.is_toy[a] else 1
                other = b if toy_side == 0 else a
                force = -world if toy_side == 0 else world
                side = self.hand_side[other]
                if side >= 0:
                    hand_contacts[side] = True
                robot_contact |= bool(self.is_robot[other])
                floor_contact |= bool(self.is_floor[other])
                # Upward load from furniture, not a sideways brush. Removed
                # furniture-transport restrictions are never terminal rules.
                upward = max(0., float(force[2]))
                if not self.is_robot[other]:
                    support_force += upward
                    if int(m.geom_bodyid[other]) == self.bed:
                        bed_force += upward
                    if other == self.desk:
                        local = desk_rotation.T @ (contact.pos-d.geom_xpos[self.desk])
                        normal = contact.frame[:3] * (-1 if toy_side == 0 else 1)
                        if (abs(local[2]-m.geom_size[self.desk, 2]) <= cfg['surface_tolerance_m']
                                and normal @ desk_rotation[:, 2] > .5):
                            desk_force += upward
            if ((self.is_foot[a] and self.is_floor[b]) or
                    (self.is_foot[b] and self.is_floor[a])):
                foot = a if self.is_foot[a] else b
                body = int(m.geom_bodyid[foot])
                mujoco.mj_jac(m, d, self.jacp, self.jacr, contact.pos, body)
                foot_slip = max(foot_slip, float(np.linalg.norm((self.jacp @ self.pre_qvel)[:2])))
                supported_feet.add(body)
            if bool(self.is_robot[a]) != bool(self.is_robot[b]):
                other = b if self.is_robot[a] else a
                robot_geom = a if self.is_robot[a] else b
                if not self.is_floor[other] and not self.is_toy[other] and self.hand_side[robot_geom] < 0:
                    penetration = max(penetration, float(max(0., -contact.dist)))
        hand_contact = any(hand_contacts)
        threshold = self.weight * cfg['support_weight_fraction']
        furniture_supported = support_force > threshold
        self.unsupported_time = 0. if supported_feet else self.unsupported_time + dt
        active = self.active_hand
        if active is None or not hand_contacts[('left', 'right').index(active)]:
            active = next((s for i, s in enumerate(('left', 'right')) if hand_contacts[i]), None)
        slip = shake = None
        if active is not None:
            relative = self.hand_rotations[active].T @ (self.com-self.hand_positions[active])
            if active != self.active_hand or self.relative_origin is None:
                self.relative_origin = relative.copy()
                self.previous_relative = relative.copy()
            slip = float(np.linalg.norm(relative-self.relative_origin))
            shake = float(np.linalg.norm(relative-self.previous_relative) / dt)
            self.previous_relative = relative.copy()
        else:
            self.relative_origin = self.previous_relative = None
        self.active_hand = active
        nearest = min(self.hand_positions, key=lambda s: np.linalg.norm(self.hand_positions[s]-self.com))
        side = active or nearest
        hand_v = self.hand_velocities[side]
        previous = self.previous_hand_v.get(side)
        hand_acc = 0. if previous is None else float(np.linalg.norm(hand_v-previous) / dt)
        self.previous_hand_v = {key: value.copy() for key, value in self.hand_velocities.items()}
        jacc = (0. if self.previous_joint_v is None else
                float(np.sqrt(np.mean(((self.joint_velocity-self.previous_joint_v)/dt)**2))))
        self.previous_joint_v = self.joint_velocity.copy()
        limits, spans = self.joint_limits, self.joint_spans
        margin = np.minimum(self.joint_position-limits[:, 0], limits[:, 1]-self.joint_position)/spans
        at_limit = margin < .01
        pushing = ((self.joint_position <= self.limit_low) & (self.joint_velocity < -.01) |
                   (self.joint_position >= self.limit_high) & (self.joint_velocity > .01))
        shoulder = self.hand_positions[side]
        shoulder_id = self.shoulder_ids[side]
        extension = float(np.linalg.norm(shoulder-d.xpos[shoulder_id])) if shoulder_id >= 0 else None
        measurement = {
            'sim_time_s': end, 'sample_time_s': self.sample_time, 'dt': dt,
            'com_z_m': float(self.com[2]), 'linear_speed_m_s': float(np.linalg.norm(self.linear)),
            'angular_speed_rad_s': float(np.linalg.norm(self.angular)),
            'hand_distance_m': self._hand_distance(), 'hand_contact': hand_contact,
            'left_contact': hand_contacts[0], 'right_contact': hand_contacts[1],
            'robot_contact': robot_contact, 'floor_contact': floor_contact,
            'furniture_supported': furniture_supported, 'bed_supported': bed_force > threshold,
            'desk_supported': desk_force > threshold,
            'desk_force_weight_ratio': desk_force/max(self.weight, 1e-9),
            'relative_slip': slip, 'relative_shake': shake,
            'hand_acceleration': hand_acc, 'approach_speed': float(np.linalg.norm(hand_v)),
            'target_motion': float(np.linalg.norm(self.linear)),
            'lowering_speed': max(0., -float(self.linear[2])),
            'desk_impact': desk_force/max(self.weight, 1e-9),
            'placement_motion': float(np.linalg.norm(self.linear)),
            'residual_motion': max(float(np.linalg.norm(self.linear)),
                                   float(np.linalg.norm(self.angular))*cfg['stable_linear_speed_m_s']/cfg['stable_angular_speed_rad_s']),
            'tilt_rad': float(np.arccos(np.clip(d.xmat[self.root].reshape(3, 3)[2, 2], -1, 1))),
            'body_sway_rad_s': float(np.linalg.norm(self.root_w[:2])),
            'foot_slip_m_s': foot_slip, 'unsupported_s': self.unsupported_time,
            'joint_limit_pressure': float(np.mean(at_limit & pushing)),
            'joint_acceleration': jacc, 'arm_extension_m': extension,
            'robot_furniture_penetration_m': penetration,
            'fallen': bool(self.root_position[2] < cfg['robot_fall_height_m'] or
                           np.max(np.abs(self.rpy[:2])) > cfg['robot_fall_roll_pitch_rad']),
            'base_x_m': float(self.root_position[0]), 'base_y_m': float(self.root_position[1]),
            **self._bounds(),
        }
        measurement['finite'] = bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()
                                     and np.isfinite(d.ctrl).all())
        self.latest = measurement
        elapsed = self._pre_cost + time.perf_counter()-finished_started
        self.timings['count'] += 1; self.timings['total_s'] += elapsed
        self.timings['max_s'] = max(self.timings['max_s'], elapsed)
        return measurement

    def initial(self):
        # Initial state is read before the first integration step; never score
        # or count its contacts as a physical sample.
        return {'sim_time_s': float(self.data.time), 'com_z_m': float(self.data.xipos[self.toy, 2]),
                'base_x_m': float(self.data.xpos[self.root, 0]),
                'base_y_m': float(self.data.xpos[self.root, 1])}
