import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    'native_xiaomi_inference_contract',
    ROOT/'portable/conda_training/specialized/native_v4/xiaomi_inference.py')
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)


class NativeXiaomiInference(unittest.TestCase):
    def write_run(self, root, *, step=2, actual=2, tactile=True, state=72, action=104):
        checkpoint = root/'final_model'
        checkpoint.mkdir()
        (checkpoint/'model_config.json').write_text(json.dumps(dict(
            model='XiaomiXR1', tactile=tactile, state=state, action=action,
            horizon=30, fps=30, steps=40000)))
        (checkpoint/'integrity.json').write_text(json.dumps(dict(step=step, tensors=1153)))
        (root/'result.json').write_text(json.dumps(dict(passed=True, step=actual)))
        return checkpoint

    def test_actual_short_step_is_not_the_scheduler_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = self.write_run(Path(tmp))
            _, _, contract, integrity = native.read_contract(checkpoint)
            self.assertEqual(contract['steps'], 40000)
            self.assertEqual(integrity['step'], 2)
            (checkpoint.parent/'result.json').write_text(json.dumps(dict(passed=True, step=40000)))
            with self.assertRaisesRegex(ValueError, 'completed-step'):
                native.read_contract(checkpoint)

    def test_mixed_embodiment_and_unsuccessful_native_run_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = self.write_run(Path(tmp), state=72, action=78)
            with self.assertRaisesRegex(ValueError, 'embodiment'):
                native.read_contract(checkpoint)
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = self.write_run(Path(tmp), step=True, actual=True)
            with self.assertRaisesRegex(ValueError, 'completed-step'):
                native.read_contract(checkpoint)
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = self.write_run(Path(tmp))
            (checkpoint.parent/'result.json').write_text(json.dumps(dict(passed=False, step=2)))
            with self.assertRaisesRegex(ValueError, 'completed-step'):
                native.read_contract(checkpoint)

    def test_current_wuji_and_gripper_values_are_kept_without_conversion(self):
        for state, shape in [(72, (2, 1, 24, 32)), (46, (2, 1, 3, 11))]:
            touch = np.linspace(0, 1, np.prod(shape), dtype=np.float32).reshape(shape)
            result = native.tactile_observation(dict(tactile=True, state=state), touch, True, 867)
            self.assertIs(result, touch)
            self.assertEqual(result.tobytes(), touch.tobytes())
            masked = native.tactile_observation(dict(tactile=True, state=state), touch, False, 867)
            self.assertIs(masked, touch)

    def test_incompatible_touch_or_presence_is_rejected_without_padding(self):
        contract = dict(tactile=True, state=46)
        touch = np.zeros((2, 1, 3, 11), np.float32)
        for wrong in [np.zeros((2, 1, 24, 32), np.float32), touch.astype(np.float64), touch+np.float32(2), touch+np.float32(np.nan)]:
            with self.assertRaises(ValueError):
                native.tactile_observation(contract, wrong, True, 0)
        with self.assertRaisesRegex(ValueError, 'one boolean'):
            native.tactile_observation(contract, touch, np.array([True, False]), 0)
        with self.assertRaisesRegex(ValueError, 'one boolean'):
            native.tactile_observation(contract, touch, True, -1)
        with self.assertRaisesRegex(ValueError, 'no-tactile'):
            native.tactile_observation(dict(tactile=False, state=46), touch, True, 0)
        self.assertIsNone(native.tactile_observation(dict(tactile=False, state=72), None, True, 0))


if __name__ == '__main__':
    unittest.main()
