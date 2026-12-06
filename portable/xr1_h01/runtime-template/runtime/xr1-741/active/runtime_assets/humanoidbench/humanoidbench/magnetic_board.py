"""Short-range magnetic attraction and passive damping for the board eraser.

Call before each mj_step. Attraction and drag are bounded world-space wrenches;
contact friction supports the eraser. No pose or velocity is assigned here.
"""
import numpy as np
import mujoco


class MagneticBoard:
    def __init__(self, model):
        self.board = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'O05')
        self.eraser = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'O14')
        self.previous = np.zeros(3)
        # Keep the attraction vector separate: the scorer reads ``previous``
        # as evidence of magnetism, never as evidence of viscous drag.
        self.previous_drag = np.zeros(6)
        self.max_force = 4.0
        self.range_m = .03
        self.normal_damping = 3.0
        self.tangent_damping = .6
        self.angular_damping = .003
        self.max_drag_force = 4.0
        self.max_drag_torque = .06
        self._board_geoms = [g for g in range(model.ngeom)
                             if model.geom_bodyid[g] == self.board and model.geom_group[g] == 2]
        self._eraser_geoms = [g for g in range(model.ngeom)
                              if model.geom_bodyid[g] == self.eraser and model.geom_group[g] == 2]
        self._eraser_velocity = np.zeros(6)
        self._board_velocity = np.zeros(6)

    @staticmethod
    def _limit(vector, limit):
        magnitude = float(np.linalg.norm(vector))
        return vector * min(1., limit / max(magnitude, 1e-12))

    def apply(self, m, d):
        if self.board < 0 or self.eraser < 0:
            return
        # Remove only our preceding wrench; preserve the caller's other forces.
        d.xfrc_applied[self.eraser, :3] -= self.previous
        d.xfrc_applied[self.eraser] -= self.previous_drag
        self.previous[:] = 0
        self.previous_drag[:] = 0
        rotation = d.xmat[self.board].reshape(3, 3)
        normal = rotation @ np.array([0., -1., 0.])
        local = rotation.T @ (d.xipos[self.eraser] - d.xpos[self.board])
        if abs(local[0]) > .82 or not .05 < local[2] < .95:
            return
        offset = max((float((d.geom_xpos[g] - d.xpos[self.board]) @ normal)
                      + float(np.abs(d.geom_xmat[g].reshape(3, 3).T @ normal) @ m.geom_size[g])
                      for g in self._board_geoms
                      if float(np.abs(d.geom_xmat[g].reshape(3, 3).T @ rotation[:, 2])
                               @ m.geom_size[g]) > .2), default=.04)
        plane = d.xpos[self.board] + normal * offset
        gap = min((float((d.geom_xpos[g] - plane) @ normal)
                   - float(np.abs(d.geom_xmat[g].reshape(3, 3).T @ normal) @ m.geom_size[g])
                   for g in self._eraser_geoms), default=10.)
        if not -.01 < gap < self.range_m:
            return
        coupling = (1 - max(0., gap) / self.range_m) ** 2
        attraction = -normal * self.max_force * coupling
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.eraser,
                                self._eraser_velocity, 0)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.board,
                                self._board_velocity, 0)
        angular = self._eraser_velocity[:3] - self._board_velocity[:3]
        board_at_eraser = (self._board_velocity[3:]
                           + np.cross(self._board_velocity[:3],
                                      d.xipos[self.eraser] - d.xipos[self.board]))
        linear = self._eraser_velocity[3:] - board_at_eraser
        normal_velocity = normal * float(linear @ normal)
        tangent_velocity = linear - normal_velocity
        drag = -coupling * (self.normal_damping * normal_velocity
                            + self.tangent_damping * tangent_velocity)
        torque = -coupling * self.angular_damping * angular
        # Both bounded drag terms dissipate relative motion. There is no
        # position/orientation spring that could snap an unheld eraser to a pose.
        self.previous[:] = attraction
        self.previous_drag[:3] = self._limit(drag, self.max_drag_force)
        self.previous_drag[3:] = self._limit(torque, self.max_drag_torque)
        d.xfrc_applied[self.eraser, :3] += self.previous
        d.xfrc_applied[self.eraser] += self.previous_drag
