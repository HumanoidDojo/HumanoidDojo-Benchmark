"""RoboSuite robot adapter for G1 locomotion and Dex3-1 manipulation."""
from .fixed_base_robot import FixedBaseRobot


class G1Dex3Robot(FixedBaseRobot):
    def setup_references(self):
        super().setup_references()
        import mujoco
        # Match the AMO deployment solver; PGS also handles the dense multi-finger
        # contact set without Newton's rank-deficient sparse-Hessian failure.
        self.sim.model._model.opt.solver = mujoco.mjtSolver.mjSOL_PGS
        self.sim.model._model.opt.iterations = 50

    def _load_controller(self):
        # Keep torch optional for all existing robots.
        from robosuite.controllers.g1_dex3_controller import G1Dex3Controller
        controller_type = self.composite_controller_config.get('type')
        controller_kwargs = {}
        if controller_type == 'G1_SONIC_DEX3':
            from robosuite.controllers.g1_sonic_controller import G1SonicController
            controller_class = G1SonicController
            controller_kwargs['sonic_root'] = self.composite_controller_config.get('sonic_root')
        elif controller_type == 'G1_AMO_DEX3':
            controller_class = G1Dex3Controller
        else:
            raise ValueError('G1Dex3 supports G1_AMO_DEX3 or G1_SONIC_DEX3')
        self.composite_controller = controller_class(
            self.sim, self.robot_model, self.gripper,
            device=self.composite_controller_config.get('device','cpu'), **controller_kwargs)

    def control(self, action, policy_step=False):
        if policy_step:
            self.composite_controller.set_goal(action)
        self.composite_controller.apply_control()
        self.torques = self.sim.data.ctrl[self._ref_arm_joint_actuator_indexes].copy()

    def create_action(self, **kwargs):
        return self.composite_controller.create_action(**kwargs)

    def solve_ik(self, side, position, rotation=None):
        return self.composite_controller.solve_ik(side,position,rotation)

    def _create_base_sensors(self, modality):
        import numpy as np
        from robosuite.utils.observables import sensor
        @sensor(modality=modality)
        def base_pos(cache):
            return self.composite_controller.balance.state()['position']
        @sensor(modality=modality)
        def base_quat(cache):
            i=self.composite_controller.balance.free_qadr
            return self.sim.data.qpos[i+3:i+7][[1,2,3,0]].copy()
        @sensor(modality=modality)
        def base_vel(cache):
            i=self.composite_controller.balance.free_vadr
            return np.array(self.sim.data.qvel[i:i+6])
        return [base_pos,base_quat,base_vel], ['base_pos','base_quat','base_vel']

    @property
    def is_mobile(self):
        return True
