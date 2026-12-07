import tempfile
import unittest
from pathlib import Path
import numpy as np
from humanoidbench import make, SCENES

class SceneTests(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(len(SCENES), 4)
        with self.assertRaises(ValueError):
            make("old_robocasa_kitchen")

    def test_step_reset_and_state_roundtrip(self):
        with make("office") as env, tempfile.TemporaryDirectory() as folder:
            initial = env.observation()
            env.step(nstep=5)
            self.assertAlmostEqual(env.data.time, env.model.opt.timestep * 5)
            path = Path(folder)/"state.npz"
            env.save_state(path)
            expected = env.observation()
            env.step(nstep=5)
            env.load_state(path)
            np.testing.assert_allclose(env.data.qpos, expected['qpos'])
            np.testing.assert_allclose(env.data.qvel, expected['qvel'])
            self.assertEqual(env.data.time, expected['time'])
            env.reset()
            np.testing.assert_allclose(env.data.qpos, initial['qpos'])
            self.assertEqual(env.data.time, 0)
            with self.assertRaises(ValueError):
                env.step(np.zeros(env.model.nu + 1))
            with self.assertRaises(ValueError):
                env.step(nstep=0)

if __name__ == '__main__':
    unittest.main()
