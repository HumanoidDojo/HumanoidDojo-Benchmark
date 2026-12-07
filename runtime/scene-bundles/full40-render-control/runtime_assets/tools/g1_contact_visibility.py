"""Read-only contact-point filtering by the three G1 capture frusta.

This uses the same moving head and wrist rigs as the rendered 640 x 480
images. It tests the camera volumes only, without ray casting or occlusion.
It never changes MuJoCo contacts, collision masks, model arrays or state.
"""
import mujoco
import numpy as np

from g1_humanoidbench_cameras import camera_fovy, camera_rigs, camera_up


class ContactVisibility:
    """Project world points into the current head/left/right camera union."""

    camera_names = ('ego_view', 'left_wrist', 'right_wrist')
    resolution = (640, 480)
    near = .01
    far = 1000.

    def __init__(self, model, *, task_objects=(), scene=None, task=None):
        self.task_objects = tuple(dict.fromkeys(task_objects))
        self.policy = ('camera_frusta_or_task' if self.task_objects
                       else 'camera_frusta_union')
        # MuJoCo orders parents before children. Include every descendant so
        # articulated handles and shelves retain the same task ownership.
        task_bodies = np.zeros(model.nbody, dtype=bool)
        for body in range(1, model.nbody):
            task_bodies[body] = (model.body(body).name in self.task_objects
                                 or task_bodies[int(model.body_parentid[body])])
        # The final entry is the explicit false sentinel for geom/flex=-1.
        self._task_geoms = np.r_[task_bodies[model.geom_bodyid], False]
        self._task_flex = np.zeros(model.nflex + 1, dtype=bool)
        for fid in range(model.nflex):
            flex_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_FLEX, fid)
            owner = 'H_doll_floor' if flex_name == 'H_doll_floor_volume' else 'deformable'
            self._task_flex[fid] = owner in self.task_objects
        rigs = camera_rigs(scene=scene, task=task)
        body_ids, eyes, bases, tan_y = [], [], [], []
        for name in self.camera_names:
            if name not in rigs:
                raise ValueError(f'Contact visibility requires camera rig {name!r}')
            body, eye, forward = rigs[name]
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
            if bid < 0:
                raise ValueError(
                    f'Contact visibility requires {name} camera body {body!r}')
            forward = np.asarray(forward, dtype=float)
            forward = forward / np.linalg.norm(forward)
            right = np.cross(forward, np.asarray(camera_up(name), dtype=float))
            length = np.linalg.norm(right)
            if not np.isfinite(length) or length <= 1e-12:
                raise ValueError(f'Contact visibility has invalid basis for {name!r}')
            right /= length
            up = np.cross(right, forward)
            body_ids.append(bid)
            eyes.append(eye)
            # Column vectors give right/up/forward projected coordinates.
            bases.append(np.column_stack((right, up, forward)))
            tan_y.append(np.tan(np.radians(camera_fovy(name, scene=scene, task=task)) / 2))
        self.body_ids = np.asarray(body_ids, dtype=int)
        self._local_eyes = np.asarray(eyes, dtype=float)
        self._local_bases = np.asarray(bases, dtype=float)
        self._tan_y = np.asarray(tan_y, dtype=float)
        self._tan_x = self._tan_y * self.resolution[0] / self.resolution[1]

    def task_mask(self, data, indices):
        """Keep contacts involving task bodies, including hidden support."""
        indices = np.asarray(indices, dtype=int)
        return (self._task_geoms[data.contact.geom[indices]].any(axis=1)
                | self._task_flex[data.contact.flex[indices]].any(axis=1))

    def contact_mask(self, data, indices):
        indices = np.asarray(indices, dtype=int)
        return self.mask(data, data.contact.pos[indices]) | self.task_mask(data, indices)

    def mask(self, data, points):
        """Return one boolean per N x 3 world point, using current body poses.

        Empty inputs are accepted. Nonfinite points are outside all frusta.
        Boundary points are included within floating-point roundoff only.
        """
        points = np.asarray(points, dtype=float)
        if points.size == 0:
            return np.zeros(0, dtype=bool)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError('Contact visibility points must have shape (N, 3)')
        rotations = data.xmat[self.body_ids].reshape(-1, 3, 3)
        eyes = data.xpos[self.body_ids] + np.einsum(
            'cij,cj->ci', rotations, self._local_eyes)
        bases = rotations @ self._local_bases
        projected = np.einsum('nci,cij->ncj', points[:, None, :] - eyes, bases)
        depth = projected[:, :, 2]
        # Subtracting world coordinates can lose precision far from the origin.
        scale = np.maximum(np.abs(points).max(axis=1)[:, None],
                           np.abs(eyes).max(axis=1)[None, :])
        tolerance = 32 * np.finfo(float).eps * np.maximum(
            1., np.maximum(scale, np.abs(depth)))
        inside = ((depth >= self.near - tolerance)
                  & (depth <= self.far + tolerance)
                  & (np.abs(projected[:, :, 0]) <= depth * self._tan_x + tolerance)
                  & (np.abs(projected[:, :, 1]) <= depth * self._tan_y + tolerance))
        return inside.any(axis=1) & np.isfinite(points).all(axis=1)


def contact_mask(visibility, data, indices):
    """Use contact ownership when available; retain point-filter compatibility."""
    if hasattr(visibility, 'contact_mask'):
        return visibility.contact_mask(data, indices)
    return visibility.mask(data, data.contact.pos[indices])


def make_contact_visibility(env):
    scope = getattr(env, 'contact_information_scope', 'all')
    if scope == 'all':
        return None
    if scope not in ('camera', 'camera_task'):
        raise ValueError(f'Unknown contact information scope: {scope!r}')
    task = env.task or {}
    objects = (list(task.get('objects', ())) + list(task.get('scoring_candidates', ()))
               if scope == 'camera_task' else ())
    return ContactVisibility(env.model, task_objects=objects, scene=env.scene, task=task)
