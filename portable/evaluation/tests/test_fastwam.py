"""FastWAM timebase, finger ordering and native checkpoint selection contracts."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE/'adapters')]
from core import read, validate_model, action_indices
from checkpoint_layout import fastwam_checkpoint_file, validate_checkpoint
from fastwam_adapter import upsample_actions, canonical_actions, STATE_HAND_ORDER, CONTROL_HAND_ORDER


class FastWAMTests(unittest.TestCase):
    def test_registry_clock_and_state_order(self):
        spec = read(HERE/'models.json')['FastWAM']
        validate_model(spec)
        self.assertEqual((spec['action_rate_hz'], spec['action_horizon'], spec['state_dim']), (50, 160, 43))
        self.assertEqual(spec['state_joint_names'], read(HERE/'models.json')['pi05']['state_joint_names'])
        self.assertEqual(spec['required_resources'], ['wan', 'text_cache'])
        self.assertEqual(action_indices(50, 160), list(range(10)))

    def test_native_linear_interpolation_and_last_frame_hold(self):
        source = np.broadcast_to(np.arange(32, dtype=np.float32)[:, None], (32, 78))
        result = upsample_actions(source)
        self.assertEqual(result.shape, (160, 78))
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_allclose(result[:6, 0], [0, .2, .4, .6, .8, 1])
        np.testing.assert_array_equal(result[155:, 0], np.full(5, 31))
        np.testing.assert_array_equal(result[::5], source)

    def test_interpolation_preserves_native_timebase_in_replanning_segment(self):
        source = np.broadcast_to(np.arange(32, dtype=np.float32)[:, None], (32, 78))
        # Two native 100ms steps cover the first ten 50Hz control ticks.
        np.testing.assert_allclose(upsample_actions(source)[:10, 0], np.arange(10)/5)

    def test_both_predicted_hands_reordered_by_name(self):
        source = np.arange(78, dtype=np.float32)[None]
        result = canonical_actions(source, STATE_HAND_ORDER)
        np.testing.assert_array_equal(result[0, :64], np.arange(64))
        np.testing.assert_array_equal(result[0, 64:71], [68, 69, 70, 64, 65, 66, 67])
        np.testing.assert_array_equal(result[0, 71:], [75, 76, 77, 71, 72, 73, 74])
        np.testing.assert_array_equal(canonical_actions(source, CONTROL_HAND_ORDER), source)
        with self.assertRaises(ValueError):
            canonical_actions(source, ['thumb_0']*7)

    def test_invalid_outputs_rejected_before_upsampling(self):
        for value in (np.zeros((32, 64)), np.zeros((0, 78)), np.full((32, 78), np.nan)):
            with self.assertRaises(ValueError):
                upsample_actions(value)

    def test_teleop_action_order_must_not_reuse_observation_joint_order(self):
        spec = read(HERE/'models.json')['FastWAM']
        self.assertEqual(spec['parameters']['hand_order'], CONTROL_HAND_ORDER)
        self.assertEqual(spec['state_joint_names'][22], 'left_hand_index_0_joint')
        # Recorded training grasp targets: thumb_0, thumb_1, thumb_2, index_0,
        # index_1, middle_0, middle_1. They must reach the same DDS joints.
        action = np.zeros((1, 78), np.float32)
        action[0, 64:] = [0, .7, .7, -1, -1.5, -1, -1.5, 0, -.7, -.7, 1, 1.5, 1, 1.5]
        np.testing.assert_array_equal(canonical_actions(action, spec['parameters']['hand_order']), action)

    def test_native_weight_file_selection_is_explicit_and_bounded(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaises(ValueError):
                fastwam_checkpoint_file(root, {})
            (root/'step_040000.pt').write_bytes(b'fixture')
            self.assertEqual(fastwam_checkpoint_file(root, {}), root/'step_040000.pt')
            (root/'step_030000.pt').write_bytes(b'fixture')
            with self.assertRaises(ValueError):
                fastwam_checkpoint_file(root, {})
            self.assertEqual(fastwam_checkpoint_file(root, {'checkpoint_file': 'step_040000.pt'}), root/'step_040000.pt')
            for rel in ('../weights.pt', '/weights.pt'):
                with self.assertRaises(ValueError):
                    fastwam_checkpoint_file(root, {'checkpoint_file': rel})

    def test_native_layout_requires_own_training_metadata(self):
        spec = copy.deepcopy(read(HERE/'models.json')['FastWAM'])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaisesRegex(ValueError, 'config.yaml'):
                validate_checkpoint(root, spec)
            (root/'config.yaml').write_text('model: {}')
            (root/'model.pt').write_bytes(b'fixture')
            (root/'dataset_stats.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'dataset_stats'):
                validate_checkpoint(root, spec)
            (root/'dataset_stats.json').write_text(json.dumps({'state': {'default': {}}, 'action': {
                key: {} for key in ('motion_token', 'left_hand_joints', 'right_hand_joints')}}))
            validate_checkpoint(root, spec)


if __name__ == '__main__':
    unittest.main()
