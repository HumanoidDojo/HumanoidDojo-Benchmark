"""DDS worker run by SONIC's existing Python 3.10 environment (simulation only).

The inherited Unix socket keeps incompatible Python/CycloneDDS environments
separate. This program always binds DDS to lo; it has no real-robot mode.
"""
import argparse
import os
from pathlib import Path
import socket
import sys
import time
import numpy as np


def receive(sock, size):
    result=bytearray()
    while len(result)<size:
        chunk=sock.recv(size-len(result))
        if not chunk:
            raise EOFError
        result.extend(chunk)
    return bytes(result)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--fd',type=int,required=True)
    parser.add_argument('--sonic-root',type=Path,required=True)
    parser.add_argument('--teleop-host')
    parser.add_argument('--teleop-port',type=int,default=15556)
    args=parser.parse_args()
    sys.path.insert(0,str(args.sonic_root))
    sys.path.insert(0,str(args.sonic_root/'external_dependencies/unitree_sdk2_python'))
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from gear_sonic.utils.mujoco_sim.unitree_sdk2py_bridge import UnitreeSdk2Bridge
    ChannelFactoryInitialize(0,'lo')

    class TimedBridge(UnitreeSdk2Bridge):
        def __init__(self):
            self.received=[-1e20]*3
            self.messages=0
            super().__init__({'ROBOT_TYPE':'g1_29dof','NUM_MOTORS':29,
                              'NUM_HAND_MOTORS':7,'USE_SENSOR':False})

        def LowCmdHandler(self,msg):
            super().LowCmdHandler(msg)
            self.received[0]=time.monotonic()
            self.messages+=1

        def LeftHandCmdHandler(self,msg):
            super().LeftHandCmdHandler(msg)
            self.received[1]=time.monotonic()

        def RightHandCmdHandler(self,msg):
            super().RightHandCmdHandler(msg)
            self.received[2]=time.monotonic()

    bridge=TimedBridge()
    monitor=None
    if args.teleop_host:
        from g1_teleop_monitor import TeleopMonitor
        monitor=TeleopMonitor(f'tcp://{args.teleop_host}:{args.teleop_port}')
    sock=socket.socket(fileno=args.fd)
    sock.sendall(b'READY')
    fields=[('time',1),('body_q',29),('body_dq',29),('body_ddq',29),
            ('body_tau_est',29),('floating_base_pose',7),('floating_base_vel',6),
            ('floating_base_acc',6),('secondary_imu_quat',4),('secondary_imu_vel',6),
            ('left_hand_q',7),('left_hand_dq',7),('right_hand_q',7),('right_hand_dq',7)]
    try:
        while True:
            state=np.frombuffer(receive(sock,174*8),dtype='<f8')
            obs={};offset=0
            for key,n in fields:
                obs[key]=float(state[offset]) if n==1 else state[offset:offset+n]
                offset+=n
            bridge.PublishLowState(obs)
            if monitor is not None:
                monitor.poll()
            motors=[]
            for lock,msg,n in ((bridge.low_cmd_lock,bridge.low_cmd,29),
                               (bridge.left_hand_cmd_lock,bridge.left_hand_cmd,7),
                               (bridge.right_hand_cmd_lock,bridge.right_hand_cmd,7)):
                with lock:
                    motors.extend([m.q,m.dq,m.kp,m.kd,m.tau] for m in msg.motor_cmd[:n])
            ages=time.monotonic()-np.array(bridge.received)
            result=np.r_[np.asarray(motors).ravel(),ages,bridge.messages].astype('<f8')
            if monitor is not None:
                result=np.r_[result,monitor.snapshot()]
            sock.sendall(result.tobytes())
    except (EOFError,BrokenPipeError,ConnectionResetError):
        pass
    finally:
        sock.close()
        if monitor is not None:monitor.close()
        # Upstream SDK subscriber threads have no collective shutdown API.
        os._exit(0)


if __name__=='__main__':
    main()
