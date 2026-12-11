from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from acceptance.compare_physical_trajectory import joint_groups


class PhysicalJointGroupTests(unittest.TestCase):
    def test_canonical_and_interleaved_state_contracts(self):
        body = [f'g1_body_{index}_joint' for index in range(29)]
        hands = {side:[f'g1_{side}_hand_{part}_joint' for part in
                      ('index_0','index_1','middle_0','middle_1','thumb_0','thumb_1','thumb_2')]
                 for side in ('left','right')}
        canonical = body+hands['left']+hands['right']
        interleaved = body[:22]+hands['left']+body[22:]+hands['right']
        for order in (canonical, interleaved):
            groups = joint_groups(order)
            self.assertEqual([order[i] for i in groups['body29']], body)
            self.assertEqual([order[i] for i in groups['left_hand7']], hands['left'])
            self.assertEqual([order[i] for i in groups['right_hand7']], hands['right'])
        self.assertEqual(joint_groups(interleaved)['body29'], list(range(22))+list(range(29,36)))
        self.assertEqual(joint_groups(interleaved)['left_hand7'], list(range(22,29)))

    def test_refuses_ambiguous_or_non_dex3_names(self):
        for names in ([f'g1_body_{i}_joint' for i in range(43)], ['g1_left_hand_thumb_0_joint']*43):
            with self.assertRaises(ValueError):
                joint_groups(names)


if __name__ == '__main__':
    unittest.main()
