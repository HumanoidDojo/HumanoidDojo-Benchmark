"""I10's fixed pallet slot and physical load-bearing placement predicate."""
import mujoco
import numpy as np


class PalletPlacement:
    box = 'PALLET_upper_S21_1_15'
    destination = 'S21_1_15'

    @classmethod
    def applies(cls, task):
        return bool(task and task.get('id') == 'I10'
                    and task.get('objects', [])[:2] == [cls.box, cls.destination]
                    and task.get('goals', {}).get('placement', {})
                    .get(cls.destination, {}).get('support_geoms'))

    def __init__(self, evaluator):
        self.ev = evaluator
        self.m, self.d, self.g = evaluator.m, evaluator.d, evaluator.g
        self.goal = evaluator.e.task['goals']['placement'][self.destination]
        body = self.m.body(self.destination).id
        # Capture before manipulation: moving the lower carton cannot move the slot.
        self.origin = self.d.xpos[body].copy()
        self.rotation = self.d.xmat[body].reshape(3, 3).copy()
        self.supports = [self.m.geom(name).id for name in self.goal['support_geoms']]
        self.initial_top = max(self.g.geom_bounds(g)[1][2] for g in self.supports)

    def matches(self, name, destination, mode):
        return (name, destination, mode) == (self.box, self.destination, 'surface')

    def evaluate(self):
        lo, hi = self.g.bounds(self.box)
        body = self.m.body(self.box).id
        com = self.d.xipos[body]
        local = self.rotation.T @ (com-self.origin)
        a, b = np.asarray(self.goal['local_min']), np.asarray(self.goal['local_max'])
        # The authored XY limits bound the COM, not the whole carton footprint.
        xy = bool(np.all(local[:2] >= a[:2]-1e-6)
                  and np.all(local[:2] <= b[:2]+1e-6))
        top = max(self.g.geom_bounds(g)[1][2] for g in self.supports)
        bottom = float(lo[2])
        height = bool(abs(bottom-top) <= .04
                      and abs(bottom-self.initial_top) <= .04)
        box_geoms = set(self.g.ids(self.box))
        upward_force = 0.
        for index, contact in enumerate(self.d.contact):
            pair = (int(contact.geom1), int(contact.geom2))
            side = 0 if pair[0] in box_geoms else 1 if pair[1] in box_geoms else None
            if side is None or pair[1-side] not in self.supports:
                continue
            sign = -1 if side == 0 else 1
            # A side collision or friction against the lower carton is insufficient.
            if sign*float(contact.frame[2]) < .30 or contact.pos[2] > bottom+.025:
                continue
            force = np.zeros(6)
            mujoco.mj_contactForce(self.m, self.d, index, force)
            world_force = contact.frame.reshape(3, 3).T @ force[:3]
            upward_force += max(0., sign*float(world_force[2]))
        required_force = max(.05, .10*float(self.m.body_subtreemass[body])
                             *float(np.linalg.norm(self.m.opt.gravity)))
        supported = bool(upward_force >= required_force)
        return xy and height, dict(
            bounds=[lo.tolist(), hi.tolist()],
            placement_xy_basis='box_com_in_initial_pallet_slot_frame',
            box_com_world_m=com.tolist(), box_com_slot_local_m=local.tolist(),
            target_slot_local_region=[a.tolist(), b.tolist()],
            target_slot_initial_origin_m=self.origin.tolist(),
            slot_xy_ok=xy, slot_height_ok=height,
            box_bottom_z_m=bottom, actual_support_top_z_m=float(top),
            initial_slot_top_z_m=float(self.initial_top),
            required_support_geoms=list(self.goal['support_geoms']),
            support_upward_force_n=float(upward_force),
            required_support_force_n=float(required_force),
            destination_support=supported)
