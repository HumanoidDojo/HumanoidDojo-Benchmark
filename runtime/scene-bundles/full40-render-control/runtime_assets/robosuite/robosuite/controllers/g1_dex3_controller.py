"""AMO balance plus independently commanded arms and Unitree Dex3-1 hands."""
import numpy as np
import mujoco
from .g1_amo import AMOController

ARM_PARTS = ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow',
             'wrist_roll','wrist_pitch','wrist_yaw')
HAND_PARTS = ('thumb_0','thumb_1','thumb_2','middle_0','middle_1','index_0','index_1')

# Conservative demonstration workspace, NOT Unitree hardware limits. The MJCF
# retains the official limits; every arm command also respects these bounds.
# G1 elbow q=0 already bends the forearm about 90 degrees. Negative q bends it
# farther; treating q<0 as hyperextension incorrectly locked out useful poses.
RIGHT_WORKSPACE = np.deg2rad([
    [-90, 40], [-40, 10], [-60, 60], [-50, 80],
    [-40, 40], [-40, 40], [-35, 35],
])


class G1Dex3Controller:
    """32 actions: vx, vy, yaw rate, height offset, right arm/hand, left arm/hand.

    Arm actions are radian offsets from the neutral pose. Hand actions are
    absolute radians in HAND_PARTS order. The zero action stands with open hands.
    Only env.step integrates physics; this controller writes actuator torques.
    """
    _action_split_indexes = {'locomotion': (0,4), 'right': (4,11),
                             'right_gripper': (11,18), 'left': (18,25),
                             'left_gripper': (25,32)}
    part_controllers = {}

    def __init__(self, sim, robot_model, grippers, device='cpu', balance_factory=AMOController):
        self.sim, self.model, self.data = sim, sim.model._model, sim.data._data
        self.balance = balance_factory(self.model, self.data, robot_model.naming_prefix, device)
        self.arms, self.hands, self.arm_neutral = {}, {}, {}
        self.qids, self.vids, self.aids, self.ranges = {}, {}, {}, {}
        self.command_ranges = {}
        self.sites = {}
        for side in ('right','left'):
            self.arms[side] = [robot_model.naming_prefix+side+'_'+part+'_joint' for part in ARM_PARTS]
            self.hands[side] = [grippers[side].naming_prefix+side+'_hand_'+part+'_joint' for part in HAND_PARTS]
            self.arm_neutral[side] = np.array([.5,0,.2 if side=='left' else -.2,.3,0,0,0])
            self.sites[side] = self.model.site(grippers[side].important_sites['grip_site']).id
            for key, names in ((side,self.arms[side]),(side+'_gripper',self.hands[side])):
                ids = np.array([self.model.joint(n).id for n in names])
                self.qids[key] = self.model.jnt_qposadr[ids]
                self.vids[key] = self.model.jnt_dofadr[ids]
                self.aids[key] = np.array([self.model.actuator(n).id for n in names])
                self.ranges[key] = self.model.jnt_range[ids].copy()
                self.command_ranges[key] = self.ranges[key].copy()
            workspace=RIGHT_WORKSPACE.copy()
            if side=='left':
                for i in (1,2,4,6): workspace[i]=-workspace[i,::-1]
            self.command_ranges[side][:,0]=np.maximum(self.ranges[side][:,0],workspace[:,0])
            self.command_ranges[side][:,1]=np.minimum(self.ranges[side][:,1],workspace[:,1])
        low, high = np.zeros(32), np.zeros(32)
        low[:4], high[:4] = [-.4,-.25,-.6,-.25], [.6,.25,.6,.05]
        for key, (start,end) in self._action_split_indexes.items():
            if key=='locomotion': continue
            neutral = self.arm_neutral.get(key, np.zeros(7))
            bounds = self.command_ranges[key] - neutral[:, None]
            low[start:end], high[start:end] = bounds[:, 0], bounds[:, 1]
        self.action_limits = low, high
        self.ik_data = mujoco.MjData(self.model)
        self.reset()

    def reset(self):
        self.balance.reset()
        self.goal = np.zeros(32)
        self.targets = {side:self.arm_neutral[side].copy() for side in ('right','left')}
        self.targets.update({side+'_gripper':np.zeros(7) for side in ('right','left')})
        self.ik_seed = {side:self.arm_neutral[side].copy() for side in ('right','left')}
        self.ik_status = {}

    def update_state(self):
        pass

    def set_goal(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape!=(32,) or not np.isfinite(action).all():
            raise ValueError('G1Dex3 action must be 32 finite values')
        self.goal = np.clip(action,*self.action_limits)
        self.balance.set_command(*self.goal[:3], height=.75+self.goal[3])

    def apply_control(self):
        for key, target in self.targets.items():
            start,end=self._action_split_indexes[key]
            desired=self.goal[start:end]+self.arm_neutral.get(key,0.)
            rate=1.5 if key.endswith('_gripper') else .6
            target += np.clip(desired-target,-rate*self.model.opt.timestep,rate*self.model.opt.timestep)
        self.balance.arm_target = np.r_[self.targets['left'][:4],self.targets['right'][:4]]
        self.balance.wrist_target = np.r_[self.targets['left'][4:],self.targets['right'][4:]]
        self.balance.apply_control()
        for side in ('right','left'):
            # Compensate the modeled arm/hand weight while AMO balances the legs.
            aids=self.aids[side]
            limit=np.array([25.,25.,25.,25.,5.,5.,5.])
            self.data.ctrl[aids]=np.clip(self.data.ctrl[aids]+self.data.qfrc_bias[self.vids[side]],-limit,limit)
            key=side+'_gripper';aids=self.aids[key]
            torque=6*(self.targets[key]-self.data.qpos[self.qids[key]])-.15*self.data.qvel[self.vids[key]]
            # Manipulation torque cap below the hand's hardware maximum.
            # A light practice object must not be squeezed at stall torque.
            limit=np.minimum(np.abs(self.model.actuator_ctrlrange[aids]).min(axis=1),.6)
            self.data.ctrl[aids]=np.clip(torque,-limit,limit)

    def create_action(self, vx=0., vy=0., yaw_rate=0., height=.75,
                      right_arm=None, left_arm=None, right_hand=None, left_hand=None):
        action=np.zeros(32)
        action[:4]=[vx,vy,yaw_rate,height-.75]
        for side,arm,hand in [('right',right_arm,right_hand),('left',left_arm,left_hand)]:
            start,end=self._action_split_indexes[side]
            if arm is not None: action[start:end]=np.asarray(arm)-self.arm_neutral[side]
            start,end=self._action_split_indexes[side+'_gripper']
            if hand is not None: action[start:end]=hand
        return np.clip(action,*self.action_limits)

    def hand_pose(self, side, closure):
        """Convenience pinch preset; direct 7-joint hand actions remain available."""
        sign=1 if side=='left' else -1
        return np.array([0., .8, 1.2, -.9, -1.2, -.9, -1.2])*sign*np.clip(closure,0,1)

    def arm_limit_violation(self):
        """Describe an actual-state limit violation for the interactive stop."""
        for side in ('right','left'):
            q=self.data.qpos[self.qids[side]]
            for bounds,tolerance in ((self.ranges[side],np.deg2rad(.5)),
                                      (self.command_ranges[side],np.deg2rad(2))):
                bad=np.flatnonzero((q<bounds[:,0]-tolerance)|(q>bounds[:,1]+tolerance))
                if len(bad):
                    i=bad[0]
                    return f'{side} {ARM_PARTS[i]}: {np.rad2deg(q[i]):.1f} deg'
        return None

    def solve_ik(self, side, position, rotation=None, iterations=60):
        """Continuous, posture-biased IK; reject targets outside the workspace."""
        from scipy.spatial.transform import Rotation
        from scipy.optimize import least_squares
        scratch=self.ik_data
        scratch.qpos[:]=self.data.qpos
        qids=self.qids[side]
        sid=self.sites[side]
        position=np.asarray(position,dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError('IK position must contain three finite coordinates')
        previous=self.ik_seed[side].copy()
        preferred=np.array([-.8,.2 if side=='left' else -.2,0.,0.,0.,.25,0.])
        def residual(q):
            scratch.qpos[qids]=q
            mujoco.mj_kinematics(self.model,scratch)
            error=scratch.site_xpos[sid]-position
            if rotation is not None:
                ori=Rotation.from_matrix(scratch.site_xmat[sid].reshape(3,3)@np.asarray(rotation).T).as_rotvec()
                error=np.r_[error,.25*ori]
            return np.r_[error,.015*(q-previous),
                         np.array([.003,.006,.012,.003,.015,.015,.015])*(q-preferred)]
        lower=np.maximum(self.command_ranges[side][:,0]+.001,previous-.10)
        upper=np.minimum(self.command_ranges[side][:,1]-.001,previous+.10)
        bounds=(lower,upper)
        result=least_squares(residual,np.clip(self.ik_seed[side],*bounds),
                             bounds=bounds,max_nfev=iterations,ftol=1e-5,xtol=1e-5)
        residual(result.x)
        error=float(np.linalg.norm(scratch.site_xpos[sid]-position))
        angle=0. if rotation is None else float(Rotation.from_matrix(
            scratch.site_xmat[sid].reshape(3,3)@np.asarray(rotation).T).magnitude())
        accepted=error<=.015 and angle<=np.deg2rad(8) and np.max(np.abs(result.x-previous))<=.15
        self.ik_status[side]=dict(accepted=accepted,position_error=error,rotation_error=angle)
        if accepted:self.ik_seed[side]=result.x.copy()
        return self.ik_seed[side].copy(), error

    def get_action_info_dict(self):
        return {key:{'start':start,'end':end} for key,(start,end) in self._action_split_indexes.items()}
