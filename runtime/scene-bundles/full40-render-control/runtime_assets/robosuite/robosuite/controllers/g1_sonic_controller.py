"""Native MuJoCo torque adapter for the local GEAR-SONIC DDS deployment.

The external SONIC process owns all 29 body joints. No AMO policy is loaded,
and simulation time advances only through RoboCasa's env.step(). DDS transport
is supplied by the launcher, so importing robosuite never opens a connection.
"""
from functools import partial
import hashlib
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from .g1_amo import quat_to_euler
from .g1_dex3_controller import G1Dex3Controller

BODY_NAMES = [s+'_'+p+'_joint' for s in ('left','right') for p in
              ('hip_pitch','hip_roll','hip_yaw','knee','ankle_pitch','ankle_roll')]
BODY_NAMES += ['waist_yaw_joint','waist_roll_joint','waist_pitch_joint']
BODY_NAMES += [s+'_'+p+'_joint' for s in ('left','right') for p in
               ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow',
                'wrist_roll','wrist_pitch','wrist_yaw')]
DEFAULT_Q = np.array([-.312,0,0,.669,-.363,0]*2+[0,0,0]
                     +[.2,.2,0,.6,0,0,0]+[.2,-.2,0,.6,0,0,0])
DEFAULT_SONIC_ROOT = Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl')
# Tuck the thumbs during startup without pulling the other fingers into the hip.
INITIAL_HAND_CLOSURE = np.array([1., 1., 1., .5, .5, .5, .5])


def load_sonic_body_limits(sonic_root=None):
    """Read the installed SONIC model by joint name, without starting DDS/GL.

    Its body motor ctrlrange matches the native simulator's effort limits.
    Do not substitute the AMO MJCF or the manipulation demo's workspace.
    """
    root = Path(sonic_root or os.environ.get('SONIC_ROOT', DEFAULT_SONIC_ROOT))
    source = root / 'gear_sonic_deploy/g1/g1_29dof_with_hand.xml'
    raw = source.read_bytes()
    xml = ET.fromstring(raw)
    joints = {j.get('name'): j for j in xml.findall('.//worldbody//joint')}
    motors = {a.get('joint'): a for a in xml.findall('./actuator/motor')}
    position, effort = [], []
    for name in BODY_NAMES:
        joint, motor = joints[name], motors[name]
        bounds = np.array([float(v) for v in joint.attrib['range'].split()])
        ctrl = np.array([float(v) for v in motor.attrib['ctrlrange'].split()])
        force = np.array([float(v) for v in joint.attrib['actuatorfrcrange'].split()])
        if (bounds.shape != (2,) or ctrl.shape != (2,) or force.shape != (2,)
                or not np.isfinite(np.r_[bounds, ctrl, force]).all()
                or bounds[0] >= bounds[1] or ctrl[0] >= 0 or ctrl[1] <= 0
                or not np.array_equal(ctrl, force)):
            raise ValueError(f'Unsupported SONIC joint/motor limits: {name}')
        position.append(bounds); effort.append(ctrl)
    return np.array(position), np.array(effort), {
        'mode': 'sonic_native', 'model_path': str(source.resolve()),
        'model_sha256': hashlib.sha256(raw).hexdigest(), 'joint_names': BODY_NAMES,
        'joint_ranges_rad': np.array(position).tolist(),
        'motor_effort_ranges_nm': np.array(effort).tolist(),
        'target_clipping': False, 'demonstration_workspace': False,
        'workspace_braking': False, 'wrist_recovery_timeout': False,
        'workspace_auto_reset': False,
    }


class SonicBody:
    def __init__(self, model, data, prefix, device, sonic_root=None):
        self.model,self.data=model,data
        self.root=model.body(prefix+'pelvis').id
        self.torso=model.body(prefix+'torso_link').id
        self.free_id=model.joint(prefix+'pelvis').id
        self.free_qadr=model.jnt_qposadr[self.free_id]
        self.free_vadr=model.jnt_dofadr[self.free_id]
        self.joint_ids=np.array([model.joint(prefix+n).id for n in BODY_NAMES])
        self.qadr=model.jnt_qposadr[self.joint_ids]
        self.vadr=model.jnt_dofadr[self.joint_ids]
        self.actuator_ids=np.array([model.actuator(prefix+n).id for n in BODY_NAMES])
        positions, efforts, self.limit_profile = load_sonic_body_limits(sonic_root)
        # These are runtime changes on this SONIC model instance only. The
        # shared MJCF and the AMO/manual controller keep their own settings.
        model.jnt_range[self.joint_ids] = positions
        model.jnt_limited[self.joint_ids] = True
        model.jnt_actfrcrange[self.joint_ids] = efforts
        model.jnt_actfrclimited[self.joint_ids] = True
        model.actuator_ctrlrange[self.actuator_ids] = efforts
        model.actuator_ctrllimited[self.actuator_ids] = True
        model.actuator_forcerange[self.actuator_ids] = efforts
        model.actuator_forcelimited[self.actuator_ids] = True
        # Match this local SONIC deployment's g1_29dof_with_hand.xml motor
        # dynamics. The AMO configuration keeps its own damping/armature.
        model.dof_damping[self.vadr]=.05
        model.dof_armature[self.vadr]=.01
        model.dof_frictionloss[self.vadr]=.2
        model.dof_frictionloss[self.vadr[[19,20,21,26,27,28]]]=.1

    def reset(self):
        pass

    def state(self):
        i=self.free_qadr
        return {'position':self.data.qpos[i:i+3].copy(),
                'rpy':quat_to_euler(self.data.qpos[i+3:i+7]),
                'velocity':self.data.qvel[self.free_vadr:self.free_vadr+6].copy()}


class G1SonicController(G1Dex3Controller):
    """32-D compatibility action, with only the two 7-D hand slices writable.

Body references must enter SONIC through its planner/motion/teleop interface.
Passing AMO locomotion or arm actions is rejected rather than silently ignored.
"""
    def __init__(self, sim, robot_model, grippers, device='cpu', sonic_root=None):
        super().__init__(sim,robot_model,grippers,device,
                         balance_factory=partial(SonicBody, sonic_root=sonic_root))
        for side in ('left', 'right'):
            self.command_ranges[side] = self.ranges[side].copy()
            start, end = self._action_split_indexes[side]
            bounds = self.ranges[side] - self.arm_neutral[side][:, None]
            self.action_limits[0][start:end] = bounds[:, 0]
            self.action_limits[1][start:end] = bounds[:, 1]
        self.transport=None
        self.manual_hands=set()
        self.command_count=0
        # Retained for readers of older report.json files; native mode never
        # clips targets, adds workspace brakes, or starts wrist recovery timers.
        self.body_target_clips=0
        self.arm_target_clips=0
        self.arm_limit_brakes=0
        self.active_arm_limit_brakes=[]
        self.last_command=None
        # SONIC's idle pose places open thumbs close to the hips. Use the
        # shortest stable soft-contact time constant for hand contacts at this
        # timestep; preserve collision geometry and the official joint limits.
        for i in range(self.model.ngeom):
            name=self.model.geom(i).name or ''
            if name.startswith('gripper') and self.model.geom_contype[i]:
                self.model.geom_solref[i,0]=max(.004,2*self.model.opt.timestep)
                self.model.geom_priority[i]=2

    def reset(self):
        super().reset()
        self.manual_hands=set()
        self.active_arm_limit_brakes=[]
        self.wrist_recovery_started={}
        self.wrist_recovery_events=0

    def arm_limit_violation(self):
        """SONIC uses MuJoCo joint constraints, not the demo's angle-stop guard.

        Soft-constraint excursions do not trigger a local scene reset. DDS,
        nonfinite-state and fallen-robot checks remain in the transport/runner.
        """
        return None

    def set_goal(self, action):
        action=np.asarray(action,dtype=float)
        if action.shape!=(32,) or not np.isfinite(action).all():
            raise ValueError('G1 SONIC action must contain 32 finite values')
        if np.any(action[np.r_[0:11,18:25]]):
            raise ValueError('SONIC owns the body: use its planner or motion reference, not AMO/IK actions')
        self.goal=np.clip(action,*self.action_limits)

    def solve_ik(self, *args, **kwargs):
        raise ValueError('Send full-body/teleop references to SONIC; independent AMO arm IK is unavailable')

    def snapshot(self):
        """Fixed binary wire format, body and hands in Unitree motor order."""
        import mujoco
        b=self.balance;d=self.data
        v=b.free_vadr;q=b.free_qadr
        torso_vel=np.zeros(6)
        mujoco.mj_objectVelocity(self.model,d,mujoco.mjtObj.mjOBJ_BODY,b.torso,torso_vel,1)
        # MuJoCo objectVelocity gives angular,linear; bridge expects linear,angular.
        parts=[np.array([d.time]),d.qpos[b.qadr],d.qvel[b.vadr],d.qacc[b.vadr],
               d.actuator_force[b.actuator_ids],d.qpos[q:q+7],d.qvel[v:v+6],
               d.qacc[v:v+6],d.xquat[b.torso],torso_vel[np.r_[3:6,0:3]]]
        for side in ('left','right'):
            key=side+'_gripper'
            # Internal hand order is thumb,middle,index; DDS is thumb,index,middle.
            order=[0,1,2,5,6,3,4]
            parts += [d.qpos[self.qids[key]][order],d.qvel[self.vids[key]][order]]
        return np.concatenate(parts)

    def exchange(self):
        if self.transport is None:
            return None
        command=self.transport.exchange(self.snapshot())
        self.last_command=command
        self.command_count+=1
        return command

    def apply_control(self):
        command=self.exchange()
        if command is None:
            # During env.reset, before the external process is attached.
            self.data.ctrl[self.balance.actuator_ids]=0.
            return
        motors=command[:215].reshape(43,5)
        ages=command[215:218]
        if ages[0]>.25:
            raise RuntimeError('SONIC body command timed out; simulation stopped')
        b=self.balance
        # Same PD + feedforward equation as SONIC DefaultEnv.compute_body_torques.
        # Native SONIC passes q targets through, even outside the joint range;
        # the physical joint constraints and motor effort caps enforce limits.
        torque=(motors[:29,2]*(motors[:29,0]-self.data.qpos[b.qadr])
                +motors[:29,3]*(motors[:29,1]-self.data.qvel[b.vadr])+motors[:29,4])
        limits=self.model.actuator_ctrlrange[b.actuator_ids]
        self.data.ctrl[b.actuator_ids]=np.clip(torque,limits[:,0],limits[:,1])
        for k,side in enumerate(('left','right')):
            key=side+'_gripper';aids=self.aids[key]
            start,end=self._action_split_indexes[key]
            if side in self.manual_hands:
                desired=self.goal[start:end]
            elif self.data.time<getattr(self,'initial_hand_hold_until',0):
                desired=self.hand_pose(side,1.)*INITIAL_HAND_CLOSURE
            else:
                if ages[k+1]>.5:
                    desired=self.targets[key].copy()
                else:
                    desired=motors[29+7*k:36+7*k,0][[0,1,2,5,6,3,4]]
            desired=np.clip(desired,*self.ranges[key].T)
            self.targets[key]+=np.clip(desired-self.targets[key],
                                        -1.5*self.model.opt.timestep,1.5*self.model.opt.timestep)
            torque=6*(self.targets[key]-self.data.qpos[self.qids[key]])-.15*self.data.qvel[self.vids[key]]
            self.data.ctrl[aids]=np.clip(torque,-.6,.6)
