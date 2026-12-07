"""Unitree Dex3-1 hands, with seven independently actuated joints per hand."""
import numpy as np
from robosuite.models.grippers.gripper_model import GripperModel
from robosuite.utils.mjcf_utils import xml_path_completion


class Dex3LeftHand(GripperModel):
    side = 'left'

    def __init__(self, idn=0):
        super().__init__(xml_path_completion(f'grippers/dex3_1_{self.side}.xml'), idn=idn)

    def format_action(self, action):
        return np.asarray(action, dtype=float)

    @property
    def init_qpos(self):
        return np.zeros(7)

    @property
    def _important_geoms(self):
        thumb = [f'{self.side}_hand_thumb_{i}_link_collision_0' for i in range(3)]
        fingers = [f'{self.side}_hand_{f}_{i}_link_collision_0'
                   for f in ('index', 'middle') for i in range(2)]
        return dict(left_finger=thumb, right_finger=fingers,
                    left_fingerpad=[thumb[-1]], right_fingerpad=[fingers[1], fingers[3]])


class Dex3RightHand(Dex3LeftHand):
    side = 'right'
