"""Replay contract checks; no policy, physics integration, or OpenGL context."""
import importlib.util
from pathlib import Path
import unittest

import mujoco as mj
import numpy as np

path = Path(__file__).parent/'runtime-template/runtime/xr1-741/deployment/mujoco_replay.py'
spec = importlib.util.spec_from_file_location('mujoco_replay', path)
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


class ReplayContract(unittest.TestCase):
    def test_twenty_hz_preserves_endpoints_and_non_grid_terminal(self):
        times = np.r_[np.arange(0, 1.001, .02), 1.014]
        indices = replay.sample_indices(times)
        self.assertEqual(indices[0], 0)
        self.assertEqual(indices[-1], len(times)-1)
        self.assertEqual(len(indices), 22)
        self.assertTrue(np.all(np.diff(indices) > 0))
        self.assertLessEqual(np.max(abs(times[indices[:-1]]-np.arange(21)/20)), .01000001)

    def test_invalid_or_oversampled_timestamps_are_rejected(self):
        for times in [np.array([0, 0]), np.array([0, np.nan]), np.array([1, 0]), np.array([0, .5])]:
            with self.assertRaises(ValueError):
                replay.sample_indices(times)
        for fps in [0, -1, float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                replay.sample_indices(np.array([0., .02]), fps)

    def test_gl_clipping_preserves_projection_and_overrides_each_update(self):
        model = mj.MjModel.from_xml_string('<mujoco><worldbody><geom type="sphere" size=".1"/></worldbody></mujoco>')
        scene = mj.MjvScene(model, maxgeom=10)
        for near in [.2605075, .148926]:
            for c in scene.camera:
                c.frustum_near = near
                c.frustum_far = 1302.54
                c.frustum_top, c.frustum_bottom = near*.7, -near*.7
                c.frustum_center, c.frustum_width = near*.1, near*1.8
            before = [[getattr(c, f)/c.frustum_near for f in ['frustum_top','frustum_bottom','frustum_center','frustum_width']] for c in scene.camera]
            scene.flags[mj.mjtRndFlag.mjRND_CULL_FACE] = 1
            replay.apply_render_settings(scene, mj)
            for c, ratios in zip(scene.camera, before):
                self.assertAlmostEqual(c.frustum_near, .01, places=8)
                self.assertEqual(c.frustum_far, 1000)
                np.testing.assert_allclose([getattr(c, f)/c.frustum_near for f in ['frustum_top','frustum_bottom','frustum_center','frustum_width']], ratios, rtol=1e-6)
            self.assertEqual(scene.flags[mj.mjtRndFlag.mjRND_CULL_FACE], 0)
            self.assertEqual(scene.flags[mj.mjtRndFlag.mjRND_SHADOW], 1)

    def test_software_renderer_rejected(self):
        with self.assertRaisesRegex(RuntimeError, 'NVIDIA EGL'):
            replay.require_nvidia(dict(vendor='Mesa', renderer='llvmpipe', version='4.5'))
        replay.require_nvidia(dict(vendor='NVIDIA Corporation', renderer='RTX 4090', version='4.6'))


if __name__ == '__main__':
    unittest.main()
