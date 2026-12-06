"""Render-only barcode aiming beam, shared by MuJoCo and Isaac mirrors.

The beam follows the scoring sensor's optical axis and stops at the nearest
physical surface. Green means geometrically aligned, not task completion.
No model geometry, collision masks, sensor state or simulation state is changed.
"""
import math

import mujoco
import numpy as np

from humanoidbench.benchmark_extensions import barcode_alignment, physical_ray


class ScannerRayVisual:
    def __init__(self, env, config=None, geom_ids=None):
        self.env = env
        self.model, self.data = env.model, env.data
        task = env.task or {}
        self.config = dict(task.get('scanner_ray_visual', {}) if config is None else config)
        self.goal = task.get('goals', {}).get('barcode_scan')
        self.enabled = bool(self.config.get('enabled', False) and self.goal)
        self.geom_ids = np.array(
            np.flatnonzero(self.model.geom_group == 2) if geom_ids is None else geom_ids,
            dtype=np.int32, copy=True)
        if (self.geom_ids.ndim != 1 or np.any(self.geom_ids < 0)
                or np.any(self.geom_ids >= self.model.ngeom)):
            raise ValueError('Scanner visualization collision IDs are invalid')
        self.geom_ids.setflags(write=False)
        if not self.enabled:
            return
        self.scanner_id = self.model.body(self.goal['scanner']).id
        self.optical_origin = np.array(self.goal['optical_origin'], dtype=float)
        self.optical_axis = np.array(self.goal['optical_axis'], dtype=float)
        if (self.optical_origin.shape != (3,) or self.optical_axis.shape != (3,)
                or not np.all(np.isfinite(self.optical_origin))
                or not np.all(np.isfinite(self.optical_axis))
                or np.linalg.norm(self.optical_axis) <= 0):
            raise ValueError('Scanner visualization optical pose is invalid')
        self.optical_axis /= np.linalg.norm(self.optical_axis)
        self.max_length = self._positive('max_length_m', 2.)
        self.beam_radius = self._positive('beam_radius_m', .002)
        self.spot_radius = self._positive('spot_radius_m', .008)

    def _positive(self, key, default):
        value = float(self.config.get(key, default))
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'Scanner visualization {key} must be finite and positive')
        return value

    def state(self):
        """Return current render geometry without advancing physics or sensors."""
        if not self.enabled:
            return None
        deleted = getattr(self.env, 'layout_deleted', set())
        if self.scanner_id in deleted:
            return None
        geom_ids = self.geom_ids
        if deleted:
            geom_ids = geom_ids[~np.isin(self.model.geom_bodyid[geom_ids], list(deleted))]
        rotation = self.data.xmat[self.scanner_id].reshape(3, 3)
        origin = self.data.xpos[self.scanner_id] + rotation @ self.optical_origin
        axis = rotation @ self.optical_axis
        distance, geom_id = physical_ray(
            self.model, self.data, origin, axis, bodyexclude=self.scanner_id,
            max_distance=self.max_length, geom_ids=geom_ids)
        hit = geom_id >= 0
        length = distance if hit else self.max_length
        aligned, _ = barcode_alignment(self.model, self.data, self.goal, geom_ids=geom_ids)
        # A deliberately short preview must not turn green for a target beyond
        # its rendered endpoint; normally the preview exceeds scanning range.
        aligned = bool(aligned and hit
                       and self.model.geom_bodyid[geom_id] == self.model.body(self.goal['box']).id)
        rgba = np.array([.05, 1., .1, 1.] if aligned else [1., .035, .015, 1.])
        return dict(origin=origin, end=origin + length * axis, hit=hit,
                    aligned=aligned, rgba=rgba, length=float(length),
                    beam_radius=self.beam_radius, spot_radius=self.spot_radius,
                    geom_id=int(geom_id))

    def append_to_scene(self, scene):
        """Append display geoms to a freshly updated MuJoCo MjvScene."""
        state = self.state()
        if state is None or scene.ngeom >= scene.maxgeom:
            return
        if state['length'] > 1e-9:
            beam = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(beam, mujoco.mjtGeom.mjGEOM_CAPSULE,
                               np.zeros(3), np.zeros(3), np.eye(3).ravel(), state['rgba'])
            mujoco.mjv_connector(beam, mujoco.mjtGeom.mjGEOM_CAPSULE,
                                 state['beam_radius'], state['origin'], state['end'])
            beam.emission = 1.
            beam.label = ''
            scene.ngeom += 1
        if state['hit'] and scene.ngeom < scene.maxgeom:
            spot = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(spot, mujoco.mjtGeom.mjGEOM_SPHERE,
                               np.full(3, state['spot_radius']), state['end'],
                               np.eye(3).ravel(), state['rgba'])
            spot.emission = 1.
            spot.label = ''
            scene.ngeom += 1
