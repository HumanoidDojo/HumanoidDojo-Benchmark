"""R10 protocol for the source scripted executor, measured from physics only."""
import math

import mujoco
import numpy as np


class CartProtocol:
    def __init__(self, evaluator):
        self.ev = evaluator
        self.e, self.m, self.d, self.g = evaluator.e, evaluator.m, evaluator.d, evaluator.g
        self.goal = self.e.task['goals']['r10_cart']
        self.cart, *items, self.checkout = self.e.task['objects']
        self.boxes = items
        self.bid = self.m.body(self.cart).id
        self.start = np.array(self.goal['start_xy'])
        self.dock = np.array(self.goal['dock_xy'])
        self.axis = np.array(self.goal['push_axis_xy'], dtype=float)
        self.axis /= np.linalg.norm(self.axis)
        self.normal = np.array([-self.axis[1], self.axis[0]])
        self.start_z = float(self.d.xpos[self.bid, 2])
        self.previous = self.d.xpos[self.bid, :2].copy()
        self.initial_xy = self.previous.copy()
        self.last_time = None
        self.path = self.driven_path = self.backward_path = 0.
        self.contact_age = math.inf
        self.ground_gap = 0.
        self.max_lateral = self.max_yaw = self.max_lift = 0.
        self.handle_seen_s = 0.
        self.handle_contact_established = False
        self.arrived = False
        self.first = None
        self.acquired = set()
        self.acquisition_seconds = {name: 0. for name in self.boxes}
        self.acquisition_states = {}
        self.checkout_placement_evidence = {}
        self.placed_since = {}
        self.violations = {}
        if np.linalg.norm(self.initial_xy-self.start) > self.goal.get('start_radius_m', .12):
            self.violations['invalid_start'] = True
        self._bad_s = {}
        self.evidence = {}

    def _violate(self, key, bad, dt, grace=.25):
        self._bad_s[key] = self._bad_s.get(key, 0.)+dt if bad else 0.
        if bad and self._bad_s[key] >= grace:
            self.violations[key] = True

    def capture(self):
        now = float(self.d.time)
        if self.last_time == now:
            return
        dt = max(0., now-self.last_time) if self.last_time is not None else 0.
        self.last_time = now
        p = self.d.xpos[self.bid]
        r = self.d.xmat[self.bid].reshape(3, 3)
        delta = p[:2]-self.previous
        length = float(np.linalg.norm(delta))
        self.previous = p[:2].copy()
        cart_geoms = set(self.g.ids(self.cart))
        handle = False
        wheel_loads = {f'R10_cart_wheel_{end}_{side}': 0.
                       for end in ('front', 'rear') for side in ('left', 'right')}
        box_hands = {name: False for name in self.boxes}
        box_geoms = {name: set(self.g.ids(name)) for name in self.boxes}
        cargo_geom_owner = {gid: name for name, gids in box_geoms.items() for gid in gids}
        box_upward_loads = {name: {} for name in self.boxes}
        for index, c in enumerate(self.d.contact):
            force = np.zeros(6)
            mujoco.mj_contactForce(self.m, self.d, index, force)
            for side, gid in enumerate((c.geom1, c.geom2)):
                other_gid = (c.geom2, c.geom1)[side]
                if other_gid < 0:
                    continue
                body = int(self.m.geom_bodyid[other_gid])
                name = self.m.body(body).name
                hand = (abs(force[0]) >= .05 and name.startswith('g1_')
                        and ('hand' in name or 'wrist' in name))
                applied = (-1 if side == 0 else 1)*(c.frame.reshape(3, 3).T @ force[:3])
                if gid in cart_geoms:
                    owner = self.m.body(int(self.m.geom_bodyid[gid])).name
                    normal_z = (-1 if side == 0 else 1)*float(c.frame[2])
                    if (owner in wheel_loads and name in ('world', self.goal.get('ground_body', 'Architecture'))
                            and normal_z >= .30 and c.pos[2] <= .10):
                        wheel_loads[owner] += max(0., float(applied[2]))
                    on_bar = self.m.geom(gid).name == self.goal.get('handle_geom', 'R10_cart_handle_bar')
                    handle |= hand and on_bar
                for item in self.boxes:
                    if gid not in box_geoms[item]:
                        continue
                    box_hands[item] |= hand
                    support = cargo_geom_owner.get(other_gid, self.cart if other_gid in cart_geoms else name)
                    box_upward_loads[item][support] = (box_upward_loads[item].get(support, 0.)
                                                       + float(applied[2]))
        self.contact_age = 0. if handle else self.contact_age+dt
        # Normal load transfer may leave one or more wheels unloaded.
        # The source executor follows the runtime's aggregate support policy.
        ground_load = sum(wheel_loads.values())
        ground = ground_load >= .05
        self.handle_seen_s = self.handle_seen_s+dt if handle else 0.
        self.handle_contact_established |= self.handle_seen_s >= .15
        self.path += length
        if handle or self.contact_age <= self.goal['push_contact_gap_s']:
            self.driven_path += length
        self.backward_path += max(0., -float(delta @ self.axis))
        lateral = abs(float((p[:2]-self.start) @ self.normal))
        yaw = math.acos(float(np.clip(r[:2, 0] @ self.axis / max(np.linalg.norm(r[:2, 0]), 1e-9), -1, 1)))
        lift = float(p[2]-self.start_z)
        self.max_lateral = max(self.max_lateral, lateral)
        self.max_yaw = max(self.max_yaw, yaw)
        self.max_lift = max(self.max_lift, lift)
        self.ground_gap = 0. if ground else self.ground_gap+dt
        a, b = np.array(self.goal['cargo_region_local'])
        loaded = True
        for item in self.boxes:
            local = (self.d.xipos[self.m.body(item).id]-p) @ r
            loaded &= bool(np.all(local[:2] >= a[:2]-.015) and np.all(local[:2] <= b[:2]+.015)
                           and a[2]-.025 <= local[2] <= b[2]+.08)
            if item in self.placed_since and not self._on_checkout(item):
                self.placed_since[item] = now
        self._capture_acquisitions(box_hands, box_upward_loads, dt)
        for item in self.boxes:
            low_support = any(load >= .05 and other not in self.boxes
                              and other != self.cart and not other.startswith('g1_')
                              for other, load in box_upward_loads[item].items())
            self._violate('box_drop_' + item,
                          float(self.d.xipos[self.m.body(item).id, 2]) < .30 and low_support,
                          dt, .15)
        v, w = self.ev.speed(self.cart)
        distance = float(np.linalg.norm(p[:2]-self.dock))
        progress = float((p[:2]-self.start) @ self.axis)
        observed_progress = float((p[:2]-self.initial_xy) @ self.axis)
        valid = (self.handle_contact_established
                 and distance <= self.goal['dock_radius_m'] and progress >= self.goal['minimum_push_progress_m']
                 and observed_progress >= self.goal['minimum_push_progress_m']
                 and self.driven_path/max(self.path, 1e-9) >= self.goal['driven_path_fraction_min']
                 and ground)
        self.arrived |= bool(valid)
        self.evidence = dict(legal_arrival_observed=self.arrived,
                             docked_before_unloading=self.arrived, stop_required=False,
                             cart_stop_policy='not_required', straight_push_progress_m=progress,
                             backward_path_m=self.backward_path, backward_motion_policy='allowed',
                             target_distance_m=distance, grounded=ground, loaded=loaded,
                             observed_forward_progress_m=observed_progress,
                             cart_linear_speed_mps=v, cart_angular_speed_rps=w,
                             wheel_ground_support_forces_n=wheel_loads,
                             wheel_ground_support_force_n=ground_load,
                             wheel_support_policy='aggregate_ground_load',
                             handle_contact_established=self.handle_contact_established,
                             driven_path_fraction=self.driven_path/max(self.path, 1e-9),
                             lateral_deviation_m=lateral, max_lateral_deviation_m=self.max_lateral,
                             lateral_motion_policy='telemetry_only', max_heading_error_rad=self.max_yaw,
                             heading_error_rad=yaw, heading_motion_policy='telemetry_only',
                             max_cart_lift_m=self.max_lift,
                             cart_handling_policy='telemetry_only',
                             cargo_transport_policy='telemetry_only',
                             post_arrival_cart_policy='unrestricted',
                             unload_order_policy='independent_boxes',
                             acquired_boxes=sorted(self.acquired),
                             box_acquisitions=self.acquisition_states,
                             violations=sorted(self.violations))

    def _outside_cart(self, name):
        lo, hi = self.g.bounds(name)
        corners = np.array(np.meshgrid(*zip(lo, hi))).T.reshape(-1, 3)
        local = (corners-self.d.xpos[self.bid]) @ self.d.xmat[self.bid].reshape(3, 3)
        a, b = np.array(self.goal['cargo_region_local'])
        return bool(local[:, 2].min() >= self.goal['basket_rim_local_z']+.005
                    or np.any(local.max(0)[:2] < a[:2]-.01)
                    or np.any(local.min(0)[:2] > b[:2]+.01))

    def _capture_acquisitions(self, box_hands, upward_loads, dt):
        """Latch each real extraction, including simultaneous or early ones."""
        supports = {name: {other for other, load in loads.items() if load >= .05}
                    for name, loads in upward_loads.items()}
        external = {name: {other for other in bodies
                           if other not in self.boxes and not other.startswith('g1_')}
                    for name, bodies in supports.items()}
        # Cargo resting on a shelf through another box remains externally
        # supported.  A lifted lower box can carry a second specified box.
        blocked = {name for name, bodies in external.items() if bodies}
        for _ in self.boxes:
            blocked.update(name for name in self.boxes if supports[name] & blocked)
        controlled = {name for name in self.boxes if box_hands[name] and name not in blocked}
        for _ in self.boxes:
            controlled.update(name for name in self.boxes
                              if name not in blocked and supports[name] & controlled)
        for name in self.boxes:
            measuring = name in controlled and name not in self.acquired
            outside = self._outside_cart(name) if measuring else name in self.acquired
            if name not in self.acquired:
                current = bool(measuring and outside)
                self.acquisition_seconds[name] = self.acquisition_seconds[name]+dt if current else 0.
                if current and self.acquisition_seconds[name] >= .15:
                    self.acquired.add(name)
                    self.first = self.first or name  # Telemetry only; no ordering gate.
            self.acquisition_states[name] = dict(
                hand_control=bool(box_hands[name]), controlled=name in controlled,
                fully_outside_cart_basket=outside, no_environment_support=name not in blocked,
                outside_measurement_current=measuring,
                upward_support_bodies=sorted(supports[name]),
                hold_seconds=self.acquisition_seconds[name], required_hold_seconds=.15,
                acquisition_observed=name in self.acquired)

    def _on_checkout(self, name):
        sides, _, _ = self.ev.contacts(name)
        v, w = self.ev.speed(name)
        required = self.m.geom(self.goal['checkout_support_geom']).id
        table_lo, table_hi = self.g.geom_bounds(required)
        box_lo, box_hi = self.g.bounds(name)
        bottom, tabletop = float(box_lo[2]), float(table_hi[2])
        ids = set(self.g.ids(name))
        force_up = 0.
        for index, c in enumerate(self.d.contact):
            pair = (int(c.geom1), int(c.geom2))
            if required not in pair:
                continue
            side = 0 if pair[0] in ids else 1 if pair[1] in ids else None
            if side is None or pair[1-side] != required:
                continue
            force = np.zeros(6)
            mujoco.mj_contactForce(self.m, self.d, index, force)
            sign = -1 if side == 0 else 1
            # Only the actual upper worktop carrying the box near its bottom
            # counts. Side-wall friction and other checkout geoms do not.
            if (sign*float(c.frame[2]) >= .30
                    and abs(float(c.pos[2])-tabletop) <= .025
                    and abs(float(c.pos[2])-bottom) <= .025):
                force_up += max(0., sign*float((c.frame.reshape(3, 3).T @ force[:3])[2]))
        supported = force_up >= .05
        self.checkout_placement_evidence[name] = dict(
            location_ok=supported, released=not sides, destination_support=supported,
            required_checkout_support_geom=self.goal['checkout_support_geom'],
            checkout_surface_upward_force_n=force_up,
            placement_xy_basis='actual_checkout_tabletop_support',
            placement_region_required=False, partial_overhang_allowed=True,
            actual_tabletop_bounds=[table_lo.tolist(), table_hi.tolist()],
            object_bounds=[box_lo.tolist(), box_hi.tolist()],
            actual_tabletop_top_z_m=tabletop, box_bottom_z_m=bottom,
            linear_speed=v, angular_speed=w)
        return bool(supported and not sides and v < .08 and w < .25)

    def check(self, stage, original, evidence):
        now, kind, name = float(self.d.time), stage['kind'], stage['object']
        evidence.update(r10_cart_protocol=self.evidence)
        if self.violations:
            return False, evidence
        allowed = self.arrived
        if kind == 'push':
            return bool(allowed), evidence
        if name not in self.boxes:
            return original, evidence
        if kind == 'grasp':
            original = name in self.acquired
            evidence.update(self.acquisition_states.get(name, {}))
        if kind in ('place', 'cargo'):
            original = bool(name in self.acquired and self._on_checkout(name))
            evidence.update(self.checkout_placement_evidence.get(name, {}))
            self.placed_since[name] = self.placed_since.get(name, now) if original else now
            if kind == 'cargo':
                original &= allowed and all(item in self.acquired and self._on_checkout(item)
                                            for item in self.boxes)
        return bool(original), evidence
