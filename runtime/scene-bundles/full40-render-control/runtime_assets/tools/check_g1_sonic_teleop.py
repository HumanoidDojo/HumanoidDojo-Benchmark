"""End-to-end SONIC ZMQ test with synthetic VR poses (no headset required).

Run in RoboCasa's Python; the publisher uses SONIC's teleoperation environment.
Exercises the real encoder/decoder, DDS, physical G1, Dex3 trigger IK, feedback,
and tracking-loss stop. This does not replace live headset validation.
"""
import argparse
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import time
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl')


def publisher(args):
    sys.path.insert(0,str(args.sonic_root))
    import zmq
    from gear_sonic.scripts.pico_manager_thread_server import (
        init_hand_ik_solvers,compute_hand_joints_from_inputs,FeedbackReader,process_smpl_joints)
    from gear_sonic.utils.teleop.zmq.zmq_planner_sender import build_command_message,build_planner_message,pack_pose_message
    left,right=init_hand_ik_solvers()
    feedback=FeedbackReader(zmq_feedback_host='127.0.0.1',zmq_feedback_port=args.feedback_port)
    context=zmq.Context();pub=context.socket(zmq.PUB)
    pub.bind(f'tcp://127.0.0.1:{args.port}')
    cfg={};last_command=0.;last_feedback=0.;cached_trigger=None;frame=0;smpl=None
    while True:
        if select.select([sys.stdin],[],[],0)[0]:
            line=sys.stdin.readline()
            if not line:break
            cfg.update(json.loads(line))
        if cfg.get('pause'):
            time.sleep(.01);continue
        now=time.monotonic()
        if now-last_command>.2:
            pub.send(build_command_message(cfg.get('start',False),cfg.get('stop',False),not cfg.get('pose',False)))
            last_command=now
        trigger=cfg.get('trigger',0.)
        if trigger!=cached_trigger:
            lh,rh=compute_hand_joints_from_inputs(left,right,trigger,0.,trigger,0.)
            cached_trigger=trigger
        if cfg.get('pose'):
            if smpl is None:
                import torch
                os.chdir(args.sonic_root)
                body=torch.zeros((1,69));body[0,47]=-1.25;body[0,50]=1.25
                smpl=process_smpl_joints(body,torch.zeros((1,3)),torch.zeros((1,3)))
            pub.send(pack_pose_message({
                'smpl_pose':np.repeat(smpl['smpl_pose'].numpy()[:,:63].reshape(1,21,3),5,axis=0).astype('f4'),
                'smpl_joints':np.repeat(smpl['smpl_joints_local'].numpy(),5,axis=0).astype('f4'),
                'body_quat_w':np.repeat(smpl['global_orient_quat'].numpy(),5,axis=0).astype('f4'),
                'joint_pos':np.zeros((5,29),dtype='f4'),'joint_vel':np.zeros((5,29),dtype='f4'),
                'frame_index':np.arange(frame,frame+5,dtype='i8'),
                'left_hand_joints':lh.astype('f4'),'right_hand_joints':rh.astype('f4'),
                'vr_position':np.array(cfg['positions'],dtype='f4'),
                'vr_orientation':np.array(cfg['orientations'],dtype='f4')}))
            if not cfg.get('freeze_frame'):frame+=1
        else:
            pub.send(build_planner_message(0,[0,0,0],[1,0,0],
                left_hand_position=lh.tolist(),right_hand_position=rh.tolist(),
                vr_3pt_position=cfg.get('positions'),vr_3pt_orientation=cfg.get('orientations')))
        pub.send(pack_pose_message({
            'stream_mode':np.array([1 if cfg.get('pose') else 2],dtype='i4'),
            'toggle_data_collection':np.array([False]),
            'toggle_data_abort':np.array([False])},topic='manager_state'))
        if now-last_feedback>.5:
            feedback.poll_feedback();last_feedback=now
            if feedback.full_body_q_measured is not None:
                (args.output_dir/'feedback.json').write_text(json.dumps({
                    'body_q':feedback.full_body_q_measured.tolist(),
                    'left_hand':feedback.left_hand_position_target,
                    'right_hand':feedback.right_hand_position_target}))
        time.sleep(.02)


def test(args):
    os.environ['MUJOCO_GL']='egl';os.environ['PYOPENGL_PLATFORM']='egl'
    import robosuite
    import robocasa
    from scipy.spatial.transform import Rotation
    from g1_sonic_demo import SonicProcess,initialize_pose,check_state,TeleopStopped
    from g1_dex3_demo import ContactAudit
    args.output_dir.mkdir(parents=True,exist_ok=True)
    log=open(args.output_dir/'publisher.log','w')
    sender=subprocess.Popen([str(args.sonic_root/'.venv_teleop/bin/python'),'-u',__file__,
        '--publisher','--sonic-root',str(args.sonic_root),'--output-dir',str(args.output_dir),
        '--port',str(args.port),'--feedback-port',str(args.feedback_port)],
        stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,text=True)
    def update(**values):sender.stdin.write(json.dumps(values)+'\n');sender.stdin.flush()
    env=sonic=None;report={'status':'failed','source':'synthetic SONIC VR3PT packets + actual trigger IK'}
    def key_poses(c):
        root=c.balance.root;root_rot=c.data.xmat[root].reshape(3,3)
        poses=[]
        for name,offset in [('left_wrist_yaw_link',[.18,-.025,0]),
                            ('right_wrist_yaw_link',[.18,.025,0]),('torso_link',[0,0,.35])]:
            body=c.model.body('robot0_'+name).id;rot=c.data.xmat[body].reshape(3,3)
            position=root_rot.T@(c.data.xpos[body]+rot@offset-c.data.xpos[root])
            quat=Rotation.from_matrix(root_rot.T@rot).as_quat(scalar_first=True)
            poses.append(np.r_[position,quat])
        return np.array(poses)
    try:
        env=robosuite.make('G1Dex3PickPlace',robots='G1Dex3',layout_ids=1,style_ids=1,seed=0,
            controller_configs={'type':'G1_SONIC_DEX3','body_parts':{},'sonic_root':str(args.sonic_root)},control_freq=50,
            horizon=100000,has_renderer=False,has_offscreen_renderer=False,
            use_camera_obs=False,initialization_noise=None)
        env.reset();env.hard_reset=False;initialize_pose(env,.3)
        c=env.robots[0].composite_controller
        sonic=SonicProcess(args.sonic_root,args.output_dir,'zmq_manager',teleop=True,
                           zmq_port=args.port,feedback_port=args.feedback_port,tracking_loss='stop')
        update(start=True)
        sonic.activate(c,timeout=60)
        update(start=False)
        audit=ContactAudit(env);snapshots={}
        with audit:
            for step in range(1350 if args.full_body else 1050):
                t=step/50
                if step==250:
                    ref=key_poses(c)
                    # SONIC's calibrated neck point is 0.4 m above the pelvis.
                    ref[2]=[0,0,.4,1,0,0,0]
                    update(positions=ref[:,:3].ravel().tolist(),orientations=ref[:,3:].ravel().tolist())
                if 400<=step<=500 and step%5==0:
                    target=ref.copy();target[1,:3]+=[.08*(step-400)/100,0,.06*(step-400)/100]
                    update(positions=target[:,:3].ravel().tolist())
                if step==600:update(trigger=1.)
                if step==850:update(trigger=0.)
                if step==1050:update(pose=True)
                env.step(np.zeros(32));audit.sample();check_state(c)
                if step in (249,399,599,849,1049):
                    name={249:'standing',399:'vr_baseline',599:'wrist_moved',849:'closed',1049:'opened'}[step]
                    snapshots[name]={'body':c.data.qpos[c.balance.qadr].copy(),
                        'left_hand':c.data.qpos[c.qids['left_gripper']].copy(),
                        'right_hand':c.data.qpos[c.qids['right_gripper']].copy(),
                        'key_poses':key_poses(c),'state':check_state(c)}
                    print(name,'pelvis',check_state(c)['position'][2],flush=True)
                if step==1349:
                    report['smpl_pose_final_state']=check_state(c)
                    assert sonic.teleop_status[1]<.1 and sonic.teleop_status[2]==0
            if args.full_body:update(freeze_frame=True)
            else:update(pause=True)
            lost_at=time.monotonic()
            try:
                for _ in range(100):env.step(np.zeros(32))
            except TeleopStopped as exc:
                report['stream_loss_reason']=str(exc)
                report['stream_loss_stop_s']=time.monotonic()-lost_at
            else:raise AssertionError('Missing tracking-loss stop')
        report.update(snapshots=snapshots,arm_motion=audit.arm_motion,
            arm_limit_brakes=c.arm_limit_brakes,
            max_penetration=audit.worst,warnings=c.data.warning.number.copy(),
            teleop_status=sonic.teleop_status,dds_messages=int(c.last_command[218]))
        movement=snapshots['wrist_moved']['key_poses'][1,:3]-snapshots['vr_baseline']['key_poses'][1,:3]
        report['right_wrist_displacement_m']=movement
        assert np.linalg.norm(movement)>.025,'VR target did not move the wrist'
        for side in ('left','right'):
            closed=np.linalg.norm(snapshots['closed'][side+'_hand'])
            opened=np.linalg.norm(snapshots['opened'][side+'_hand'])
            assert closed>1.5 and opened<.4,f'{side} Dex3 trigger did not close/reopen: {closed}, {opened}'
            assert audit.arm_motion[side]['hardware_violation_rad']<np.deg2rad(.5)
        assert (args.output_dir/'feedback.json').exists(),'No measured robot feedback returned to teleop'
        policy_log=(args.output_dir/'sonic.log').read_text()
        assert "Switched to mode 'teleop'" in policy_log,'No teleoperation encoder selected'
        if args.full_body:
            assert "Switched to mode 'smpl'" in policy_log,'No SMPL encoder selected'
            report['repeated_pose_frame_stop']=True
        assert not np.any(c.data.warning.number),'MuJoCo numerical warning'
        update(pause=False,stop=True)
        deadline=time.monotonic()+.8
        while time.monotonic()<deadline:
            try:c.exchange()
            except TeleopStopped as exc:
                if str(exc)=='Remote stop received':
                    report['remote_stop_received']=True;break
            time.sleep(.005)
        assert report.get('remote_stop_received'),'No remote stop command received'
        report['status']='passed'
    except BaseException as exc:
        report['error']=str(exc);raise
    finally:
        (args.output_dir/'teleop_report.json').write_text(json.dumps(report,indent=2,default=lambda x:x.tolist()))
        if sonic:sonic.close()
        if env:env.close()
        sender.terminate()
        try:sender.wait(timeout=3)
        except subprocess.TimeoutExpired:sender.kill();sender.wait()
        log.close()
    print('SONIC teleoperation protocol test passed:',args.output_dir,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publisher',action='store_true')
    parser.add_argument('--full-body',action='store_true',help='Also switch to synthetic SMPL whole-body pose input')
    parser.add_argument('--sonic-root',type=Path,default=ROOT)
    parser.add_argument('--port',type=int,default=15656,help='Synthetic publisher port')
    parser.add_argument('--feedback-port',type=int,default=15657,help='Synthetic publisher feedback port')
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args()
    if args.output_dir is None:
        args.output_dir=HERE/'g1-sonic-teleop'/('full-body-test' if args.full_body else 'protocol-test')
    if args.publisher:publisher(args)
    else:test(args)
