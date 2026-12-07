"""Free-root G1 with 29 body joints and separately mounted Dex3-1 hands."""
import numpy as np
from robosuite.models.robots.manipulators.manipulator_model import ManipulatorModel
from robosuite.utils.mjcf_utils import xml_path_completion


class G1Dex3(ManipulatorModel):
    arms = ['right', 'left']

    def __init__(self, idn=0):
        super().__init__(xml_path_completion('robots/g1_dex3/robot.xml'), idn=idn)

    @property
    def free_root_joint(self):
        return self.naming_prefix + 'pelvis'

    @property
    def default_base(self):
        return 'NullBase'

    @property
    def default_gripper(self):
        return {'right': 'Dex3RightHand', 'left': 'Dex3LeftHand'}

    @property
    def default_controller_config(self):
        return {arm: 'default_g1_dex3' for arm in self.arms}

    @property
    def init_qpos(self):
        values = {}
        for side in ('left', 'right'):
            values.update({f'{side}_{part}_joint': q for part, q in zip(
                ('hip_pitch','hip_roll','hip_yaw','knee','ankle_pitch','ankle_roll'),
                (-.1,0,0,.3,-.2,0))})
            values.update({f'{side}_{part}_joint': q for part, q in zip(
                ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow'),
                (.5,0,.2 if side=='left' else -.2,.3))})
        return np.array([values.get(name,0.) for name in self._joints])

    def update_joints(self):
        self._arms_joints = [self.naming_prefix + side + '_' + part + '_joint'
                            for side in self.arms for part in
                            ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow',
                             'wrist_roll','wrist_pitch','wrist_yaw')]
        self._torso_joints = [j for j in self.joints if 'waist_' in j]
        self._legs_joints = [j for j in self.joints if j not in self._arms_joints+self._torso_joints]

    def update_actuators(self):
        self._arms_actuators = self._arms_joints.copy()
        self._torso_actuators = self._torso_joints.copy()
        self._legs_actuators = self._legs_joints.copy()

    @property
    def _eef_name(self):
        return {arm: arm + '_eef' for arm in self.arms}

    @property
    def arm_type(self):
        return 'bimanual'

    @property
    def bottom_offset(self):
        return np.array([0.,0.,-1.])

    @property
    def base_xpos_offset(self):
        return {'empty':(-.5,0,0), 'bins':(-.5,-.1,0),
                'table':lambda length: (-.3-length/2,0,0)}

    @property
    def top_offset(self):
        return np.array([0.,0.,.6])

    @property
    def _horizontal_radius(self):
        return .45
