"""R10-only, read-only shopping-cart transport and unloading evidence.

All measurements come from current MuJoCo bodies and solved contacts.  No
controller, pose, geometry or contact force is changed by this module.
"""
from __future__ import annotations

import copy
import math

import mujoco
import numpy as np


GOAL_DEFAULTS = {
    'version': 'r10-cart-two-boxes-v10-dock-area-20261124',
    'cart': 'R10_shopping_cart',
    'start_xy': [4.68, 1.50], 'dock_xy': [3.18, 1.50],
    'push_axis_xy': [-1., 0.], 'push_distance_m': 1.50,
    'handle_site': 'R10_shopping_cart_push_handle',
    'handle_geom': 'R10_cart_handle_bar', 'ground_body': 'Architecture',
    'cargo_region_local': [[-.30, -.24, .55], [.34, .24, .82]],
    'basket_rim_local_z': .82,
    'checkout_body': 'R01', 'checkout_support_geom': 'retail_c252',
    'placement_policy': 'actual_checkout_surface_support',
    'dock_radius_m': .30, 'lateral_motion_policy': 'telemetry_only',
    'start_radius_m': .12, 'cart_handling_policy': 'telemetry_only',
    'heading_motion_policy': 'telemetry_only',
    'backward_motion_policy': 'allowed', 'cargo_transport_policy': 'telemetry_only',
    'driven_path_fraction_min': .80, 'push_contact_gap_s': .15,
    'wheel_support_policy': 'aggregate_ground_load',
    'cart_stop_policy': 'not_required', 'stop_required': False,
    'minimum_push_progress_m': 1.20,
    'cargo_ids': ['R20', 'R23'], 'one_item_at_a_time': False,
    'unload_order_policy': 'independent_boxes', 'post_arrival_cart_policy': 'unrestricted',
    'unloading_requires_docked_cart': False,
    'instruction_en': 'Push the shopping cart to the checkout counter. Place both boxed products from the cart on the checkout counter.',
}


def rules(objects):
    cart, first, second, checkout = objects
    def row(kind, obj, dest=None, **kw):
        return dict(kind=kind, object=obj, destination=dest, r10_cart=True, **kw)
    return [
        row('push_contact', cart, required_hold_s=0.),
        row('push_enter', cart, after=(0,), required_hold_s=0.),
        row('acquire', first, required_hold_s=0., cart_box_slot=0),
        row('place', first, checkout, after=(2,), retain=True, cart_box_slot=0),
        row('acquire', second, required_hold_s=0., cart_box_slot=1),
        row('place', second, checkout, after=(4,), retain=True, cart_box_slot=1),
    ]


class R10CartEvidence:
    def __init__(self, observer):
        self.o = observer
        self.goal = copy.deepcopy(GOAL_DEFAULTS)
        self.goal.update(observer.task.get('goals', {}).get('r10_cart', {}))
        self.cart = observer.objects[0]
        self.boxes = list(observer.objects[1:3])
        self.bid = observer.m.body(self.cart).id
        self.start_pos = observer.d.xpos[self.bid].copy()
        self.start_rotation = observer.d.xmat[self.bid].reshape(3, 3).copy()
        self.start = np.asarray(self.goal['start_xy'], dtype=float)
        self.dock = np.asarray(self.goal['dock_xy'], dtype=float)
        self.axis = np.asarray(self.goal['push_axis_xy'], dtype=float)
        self.axis /= max(float(np.linalg.norm(self.axis)), 1e-9)
        self.lateral = np.array([-self.axis[1], self.axis[0]])
        self.previous = self.start_pos.copy()
        self.forward_path = self.backward_path = self.driven_path = self.path = 0.
        self.contact_age = math.inf
        self.handle_contact_s = 0.
        self.handle_contact_established = False
        self.ground_gap = 0.
        self.max_lateral = self.max_yaw = self.max_lift = 0.
        self.acquired_boxes = set()
        self.acquisition_seconds = {name: 0. for name in self.boxes}
        self.acquisition_evidence = {}
        self.acquisition_order = []
        self.legal_arrival = False
        self.evidence = {}
        self._bad_seconds = {}
        self.available = ('r10_cart' in observer.task.get('goals', {})
                          and self.cart == self.goal['cart'])
        if not self.available:
            observer._missing('r10_cart_goal', 'R10 缺少购物车起点、停靠区和载物空间的明确任务绑定')
        if np.linalg.norm(self.start_pos[:2]-self.start) > self.goal['start_radius_m']:
            self.available = False
            observer._missing('r10_cart_start', 'R10 评分开始时购物车不在指定起点，无法证明完整推行过程')
        site = mujoco.mj_name2id(observer.m, mujoco.mjtObj.mjOBJ_SITE, self.goal['handle_site'])
        if site >= 0 and self.cart in observer._handle_sites:
            observer._handle_sites[self.cart] = site
        elif self.available:
            self.available = False
            observer._missing('r10_cart_handle', 'R10 购物车缺少指定推把接触测量点')

    def _fail(self, key, bad, dt, message, evidence, grace=None):
        duration = self._bad_seconds.get(key, 0.) + dt if bad else 0.
        self._bad_seconds[key] = duration
        if bad and duration >= (self.o.thresholds['constraint_grace_s'] if grace is None else grace):
            self.o.constraints_ok = False
            self.o._fatal('constraint:r10_' + key, message,
                          dict(evidence, sustained_s=duration, r10_task_version=self.goal['version']))

    def _local_box(self, name):
        o = self.o
        bid = o.m.body(name).id
        rotation = o.d.xmat[self.bid].reshape(3, 3)
        return rotation.T @ (o.d.xipos[bid]-o.d.xpos[self.bid])

    def _cargo(self):
        a, b = np.asarray(self.goal['cargo_region_local'], dtype=float)
        states = {}
        for name in self.boxes:
            local = self._local_box(name)
            # Containment is telemetry; handling outside the basket is allowed.
            contained = bool(np.all(local[:2] >= a[:2]-.015)
                             and np.all(local[:2] <= b[:2]+.015)
                             and a[2]-.025 <= local[2] <= b[2]+.08)
            contact = self.o._contact_snapshot[name]
            states[name] = dict(contained=contained, com_in_cart_local_m=local.tolist(),
                               hand_contact_sides=sorted(contact['hands']))
        return all(x['contained'] for x in states.values()), states

    def _capture_acquisitions(self, contacts, dt):
        """Track each box independently, including simultaneous or stacked carry."""
        o = self.o
        cargo_bodies = set().union(*(o.groups[n] for n in self.boxes))
        supports = {n: contacts[n]['upward_load_bodies'] for n in self.boxes}
        blocked = {n for n in self.boxes if supports[n] - cargo_bodies}
        for _ in self.boxes:
            blocked_bodies = set().union(*(o.groups[n] for n in blocked)) if blocked else set()
            blocked.update(n for n in self.boxes if supports[n] & blocked_bodies)
        controlled = {n for n in self.boxes if contacts[n]['hands'] and n not in blocked}
        for _ in self.boxes:
            controlled_bodies = set().union(*(o.groups[n] for n in controlled)) if controlled else set()
            controlled.update(n for n in self.boxes
                              if n not in blocked and supports[n] & controlled_bodies)
        for name in self.boxes:
            if name in self.acquired_boxes:
                continue
            outside = False
            if name in controlled:
                lo, hi = o.geometry.bounds(name)
                corners = np.array(np.meshgrid(*zip(lo, hi))).T.reshape(-1, 3)
                local = (corners-o.d.xpos[self.bid]) @ o.d.xmat[self.bid].reshape(3, 3)
                a, b = np.asarray(self.goal['cargo_region_local'])
                outside = bool(local[:, 2].min() >= self.goal['basket_rim_local_z']+.005
                               or np.any(local.max(axis=0)[:2] < a[:2]-.01)
                               or np.any(local.min(axis=0)[:2] > b[:2]+.01))
            clear = name in controlled and outside and name not in blocked
            self.acquisition_seconds[name] = self.acquisition_seconds[name]+dt if clear else 0.
            self.acquisition_evidence[name] = dict(
                hand_control=name in controlled, fully_outside_cart_basket=outside,
                no_environment_support=name not in blocked,
                controlled_seconds=self.acquisition_seconds[name],
                required_hold_seconds=o.thresholds['grasp_hold_s'])
            if clear and self.acquisition_seconds[name] >= o.thresholds['grasp_hold_s']:
                self.acquired_boxes.add(name)
                self.acquisition_order.append(name)

    def capture(self, contacts, dt):
        if not self.available:
            return
        o, goal = self.o, self.goal
        position = o.d.xpos[self.bid].copy()
        rotation = o.d.xmat[self.bid].reshape(3, 3)
        delta = position[:2]-self.previous[:2]
        length = float(np.linalg.norm(delta))
        forward = float(delta @ self.axis)
        progress = float((position[:2]-self.start) @ self.axis)
        observed_progress = float((position[:2]-self.start_pos[:2]) @ self.axis)
        lateral = abs(float((position[:2]-self.start) @ self.lateral))
        yaw = math.acos(float(np.clip(rotation[:2, 0] @ self.axis
                                     / max(np.linalg.norm(rotation[:2, 0]), 1e-9), -1, 1)))
        lift = float(position[2]-self.start_pos[2])
        upright = float(rotation[2, 2])
        contact = contacts[self.cart]
        handle = bool(contact['handles'] & contact['hands'])
        self.handle_contact_s = self.handle_contact_s+dt if handle else 0.
        self.handle_contact_established |= self.handle_contact_s >= o.thresholds['grasp_hold_s']
        self.contact_age = 0. if handle else self.contact_age+dt
        self.path += length
        self.forward_path += max(0., forward)
        self.backward_path += max(0., -forward)
        if handle or self.contact_age <= goal['push_contact_gap_s']:
            self.driven_path += length
        self.previous = position
        self.max_lateral = max(self.max_lateral, lateral)
        self.max_yaw = max(self.max_yaw, yaw)
        self.max_lift = max(self.max_lift, lift)
        # Only wheel-to-floor solved support is legal.  Contacts from the robot,
        # goods, countertop or lower frame cannot stand in for rolling support.
        wheel_support = [p for p in contact['support_contacts']
                         if p['body'] in ('world', goal['ground_body'])
                         and o.m.body(p.get('object_body_id', self.bid)).name.startswith('R10_cart_wheel_')
                         and p['normal_on_object_z'] >= .30 and p['position'][2] <= .10]
        wheel_loads = {f'R10_cart_wheel_{end}_{side}': 0.
                       for end in ('front', 'rear') for side in ('left', 'right')}
        for p in wheel_support:
            wheel = o.m.body(p['object_body_id']).name
            if wheel in wheel_loads:
                wheel_loads[wheel] += max(0., p['force_on_object_world_n'][2])
        # A wheel can unload under normal handle forces. Overall wheel/floor
        # support matters; requiring every wheel to carry load invents a lift.
        ground_load = sum(wheel_loads.values())
        ground = ground_load >= o.thresholds['contact_force_n']
        self.ground_gap = 0. if ground else self.ground_gap+dt
        loaded, cargo = self._cargo()
        self._capture_acquisitions(contacts, dt)
        speed, angular = o.evaluator.speed(self.cart)
        distance = float(np.linalg.norm(position[:2]-self.dock))
        driven_fraction = self.driven_path / max(self.path, 1e-9)
        arrival = (distance <= goal['dock_radius_m']
                   and progress >= goal['minimum_push_progress_m']
                   and observed_progress >= goal['minimum_push_progress_m']
                   and driven_fraction >= goal['driven_path_fraction_min']
                   and ground and o.constraints_ok
                   and bool(o._completed.get('R10-01')))
        self.legal_arrival |= bool(arrival)
        ev = dict(cart=self.cart, position_xy=position[:2].tolist(), start_xy=self.start.tolist(),
                  dock_xy=self.dock.tolist(), axis_xy=self.axis.tolist(), forward_progress_m=progress,
                  observed_forward_progress_m=observed_progress,
                  target_distance_m=distance, dock_radius_m=goal['dock_radius_m'],
                  path_m=self.path, driven_path_m=self.driven_path, driven_path_fraction=driven_fraction,
                  driven_path_fraction_min=goal['driven_path_fraction_min'],
                  lateral_deviation_m=lateral, max_lateral_deviation_m=self.max_lateral,
                  lateral_motion_policy='telemetry_only',
                  heading_error_rad=yaw, max_heading_error_rad=self.max_yaw,
                  heading_motion_policy='telemetry_only',
                  backward_path_m=self.backward_path, backward_motion_policy='allowed',
                  cart_lift_m=lift, max_cart_lift_m=self.max_lift,
                  cart_handling_policy='telemetry_only', cargo_transport_policy='telemetry_only',
                  hand_on_push_handle=handle, push_handle_contact_sides=sorted(contact['handles']),
                  push_handle_contact_seconds=self.handle_contact_s,
                  push_handle_contact_established=self.handle_contact_established,
                  ground_supported=ground, unsupported_seconds=self.ground_gap,
                  wheel_support_policy='aggregate_ground_load',
                  wheel_ground_support_force_n=ground_load,
                  wheel_ground_support_forces_n=wheel_loads, cart_upright_cos=upright,
                  cargo= cargo, loaded_cart=loaded, legal_arrival_observed=self.legal_arrival,
                  cart_stop_policy='not_required', stop_required=False,
                  linear_speed_mps=speed, angular_speed_rps=angular,
                  acquired_boxes=sorted(self.acquired_boxes),
                  box_acquisition=copy.deepcopy(self.acquisition_evidence),
                  unload_order=list(self.acquisition_order), unload_order_policy='independent_boxes',
                  post_arrival_cart_policy='unrestricted',
                  r10_task_version=goal['version'])
        self.evidence = ev
        o.constraint_evidence['r10_cart_transport'] = copy.deepcopy(ev)
        for name in self.boxes:
            body = o.m.body(name).id
            floor_drop = (float(o.d.xipos[body, 2]) < .30
                          and bool(contacts[name]['upward_load_bodies'] - o.groups[self.cart]
                                   - set().union(*(o.groups[n] for n in self.boxes))))
            self._fail('box_drop_' + name, floor_drop, dt,
                       '指定盒从购物车或手中掉落到低位支撑面', dict(ev, dropped_box=name), .15)

    def prepare_observation(self):
        # Object identities are fixed; physics-step capture records both boxes.
        return

    def _checkout_place(self, name, destination):
        # Actual tabletop support is the placement region. No whole-box or
        # centroid containment check is applied to the authored navigation area.
        o = self.o
        state = o._state(name)
        gid = mujoco.mj_name2id(o.m, mujoco.mjtObj.mjOBJ_GEOM,
                              self.goal['checkout_support_geom'])
        if gid < 0 or int(o.m.geom_bodyid[gid]) not in o.groups[destination]:
            raise ValueError('R10 指定收银台桌面碰撞几何缺失')
        lo, hi = o.geometry.geom_bounds(gid)
        tolerance = o.thresholds['bottom_contact_tol_m']
        contacts = [p for p in state['contact']['support_contacts']
                    if p.get('support_geom_id') == gid
                    and p['normal_on_object_z'] >= o.thresholds['support_normal_z_min']
                    and abs(p['position'][2]-hi[2]) <= tolerance
                    and abs(p['position'][2]-state['lo'][2]) <= tolerance]
        load = sum(max(0., p['force_on_object_world_n'][2]) for p in contacts)
        support = load >= o.thresholds['contact_force_n']
        released = name not in o._hidden_contact_objects and not state['contact']['sides']
        # The checkout is fixed; preserve the existing box speed thresholds.
        stable = (state['velocity_available']
                  and state['v'] <= o.thresholds['linear_speed_mps']
                  and state['w'] <= o.thresholds['angular_speed_rps'])
        ev = dict(location_ok=bool(contacts), released=bool(released),
                  destination_support=bool(support), destination_support_force_n=load,
                  linear_speed_mps=state['v'], relative_speed_mps=state['v'],
                  angular_speed_rps=state['w'], relative_angular_speed_rps=state['w'],
                  velocity_available=state['velocity_available'],
                  object_bounds=[state['lo'].tolist(), state['hi'].tolist()],
                  actual_tabletop_bounds=[lo.tolist(), hi.tolist()],
                  placement_basis='actual_checkout_tabletop_support',
                  placement_region_required=False, partial_overhang_allowed=True,
                  required_checkout_support_geom=self.goal['checkout_support_geom'],
                  checkout_surface_upward_force_n=load,
                  checkout_top_support_contacts=len(contacts))
        return bool(support and released and stable), ev

    def evaluate(self, rule, *, terminal=False):
        if not self.available:
            raise ValueError('R10 购物车任务区域或推把绑定不可测')
        kind, name, o = rule['kind'], rule['object'], self.o
        ev = copy.deepcopy(self.evidence)
        if kind == 'push_contact':
            return bool(self.handle_contact_established and o.constraints_ok), ev
        if kind == 'push_enter':
            return bool(self.legal_arrival and o.constraints_ok), ev
        slot = rule['cart_box_slot']
        if kind == 'acquire':
            ev.update(self.acquisition_evidence.get(name, {}))
            ev.update(object=name, box_slot=slot, acquisition_observed=name in self.acquired_boxes)
            return bool(name in self.acquired_boxes and o.constraints_ok), ev
        if kind == 'place':
            ok, placement = self._checkout_place(name, rule['destination'])
            acquired = name in self.acquired_boxes
            ev.update(object=name, box_slot=slot,
                      matching_box_acquisition_observed=bool(acquired), placement=placement)
            # A direct final arrangement cannot bypass pushing to the dock,
            # acquisition and release through the runtime terminal fast path.
            history = (all(o._completed.get(f'R10-{i:02d}', False) for i in (1, 2, 3, 5))
                       if terminal else True)
            return bool(ok and acquired and history and o.constraints_ok), ev
        raise ValueError('未知 R10 购物车阶段 ' + kind)
