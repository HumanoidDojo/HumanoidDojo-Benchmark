"""Native RoboCasa G1 / Dex3-1 keyboard operation and contact-based pick/place test."""
import argparse
import json
import os
from pathlib import Path
import threading
import time

import numpy as np


class UnreachableTarget(RuntimeError):
    pass


def prepare_arm_actions(env, side='right', joints=None, hands=None, height=.75):
    """Share the demo's fold/raise path with manual operation; keep the other arm."""
    robot=env.robots[0]; c=robot.composite_controller
    joints={s:c.targets[s].copy() for s in ('right','left')} if joints is None else joints.copy()
    hands={s:c.targets[s+'_gripper'].copy() for s in joints} if hands is None else hands.copy()
    # Fold the elbow beside the body before moving the hand over the counter.
    # A direct shoulder lift sweeps the open fingers into the counter edge.
    for phase,ready in [('fold',np.array([.5,-.15,-.2,-.8,0.,0.,0.])),
                        ('ready',np.array([0.,-.15,0.,-.8,0.,.25,0.]))]:
        if side=='left':ready=ready*np.array([1,-1,-1,1,-1,1,-1])
        before=c.data.qpos[c.qids[side]].copy()
        for i in range(250):
            t=min(1.,(i+1)/200);a=t*t*(3-2*t)
            joints[side]=before*(1-a)+ready*a
            yield phase,robot.create_action(height=height,right_arm=joints['right'],left_arm=joints['left'],
                                            right_hand=hands['right'],left_hand=hands['left'])
    c.ik_seed[side]=c.data.qpos[c.qids[side]].copy()


def scripted_actions(env):
    from scipy.spatial.transform import Rotation, Slerp
    robot=env.robots[0]; c=robot.composite_controller
    for _ in range(150): yield 'stand', robot.create_action()
    yield from prepare_arm_actions(env)
    start,goal=env.block_start.copy(),env.get_block_goal()
    yaw=env.counter.rot
    rz=Rotation.from_euler('z',yaw).as_matrix()
    outward=rz@np.array([0.,-1.,0.])
    rotation=rz@Rotation.from_euler('z',np.pi/2).as_matrix()@Rotation.from_euler('y',-.35).as_matrix()
    phases=[('pregrasp',start+.10*outward+[0,0,.10],0,5,rotation),
            ('approach',start+[0,0,.015],0,5,rotation),
            ('close',start+[0,0,.015],1,3,rotation),
            ('lift',start+[0,0,.12],1,3,rotation),
            ('move',goal+[0,0,.12],1,4,rotation),
            ('place',goal+[0,0,.025],1,4,rotation),
            ('release',goal+[0,0,.025],0,3,rotation),
            ('retreat',goal+.08*outward+[0,0,.10],0,4,rotation)]
    previous_closure=0.
    for name,position,closure,seconds,rotation in phases:
        before=c.data.site_xpos[c.sites['right']].copy()
        r0=c.data.site_xmat[c.sites['right']].reshape(3,3).copy()
        slerp=Slerp([0,1],Rotation.from_matrix([r0,rotation])) if rotation is not None else None
        for i in range(seconds*50):
            t=min(1.,(i+1)/(seconds*50*.8));a=t*t*(3-2*t)
            pos=before*(1-a)+position*a
            rot=slerp(a).as_matrix() if slerp is not None else None
            q,error=robot.solve_ik('right',pos,rot)
            if not c.ik_status['right']['accepted']:
                raise UnreachableTarget(f'{name}: IK rejected, position error {error*1000:.1f} mm, '
                                        f'orientation error {np.rad2deg(c.ik_status["right"]["rotation_error"]):.1f} deg')
            hand=c.hand_pose('right',previous_closure+(closure-previous_closure)*a)
            yield name,robot.create_action(right_arm=q,right_hand=hand)
        previous_closure=closure


def phase_state(env):
    c=env.robots[0].composite_controller
    state=c.balance.state()
    state['right_eef']=c.data.site_xpos[c.sites['right']].copy()
    state['right_arm_deg']=np.rad2deg(c.data.qpos[c.qids['right']]).copy()
    if 'g1_block' in env.objects:
        state['object']=c.data.xpos[env.obj_body_id['g1_block']].copy()
        state['grasp_contact']=bool(env._check_grasp(env.robots[0].gripper['right'],env.objects['g1_block']))
    return state


def camera_settings(camera,env):
    c=env.robots[0].composite_controller
    if env.layout_id == 0:
        # Photo meeting room: start inside the doorway looking across the table.
        # Fixed camera sensor intrinsics used for recording are unaffected.
        c.model.vis.global_.fovy=62
        camera.lookat[:]=[2.8,-1.6,1.15]
        camera.distance=4.62;camera.azimuth=144.75;camera.elevation=-6.2
        return
    camera.lookat[:]=c.data.xpos[c.balance.root]+[0,0,.15]
    camera.distance=1.8;camera.elevation=-22
    camera.azimuth=np.rad2deg(env.init_robot_base_ori_anchor[2])+45


class ContactAudit:
    """Record penetration at every physics step, not just the 50 Hz actions."""
    def __init__(self, env):
        self.robot=env.robots[0]
        c=self.robot.composite_controller
        self.model,self.data=c.model,c.data
        self.phase='stand'
        self.samples=0
        self.worst={}
        self.names=[self.model.geom(i).name or f'geom_{i}' for i in range(self.model.ngeom)]
        self.is_robot=np.array([self.model.body(b).name.startswith(('robot0_','gripper0_'))
                                for b in self.model.geom_bodyid])
        self.original_control=self.robot.control
        self.arm_motion={s:dict(min_deg=np.full(7,np.inf),max_deg=np.full(7,-np.inf),
                               max_speed_rad_s=np.zeros(7),hardware_violation_rad=0.,
                               workspace_violation_rad=0.) for s in ('left','right')}

    def sample(self):
        self.samples+=1
        c=self.robot.composite_controller
        for side,stats in self.arm_motion.items():
            q=self.data.qpos[c.qids[side]];degrees=np.rad2deg(q)
            stats['min_deg']=np.minimum(stats['min_deg'],degrees)
            stats['max_deg']=np.maximum(stats['max_deg'],degrees)
            stats['max_speed_rad_s']=np.maximum(stats['max_speed_rad_s'],np.abs(self.data.qvel[c.vids[side]]))
            for name,bounds in [('hardware',c.ranges[side]),('workspace',c.command_ranges[side])]:
                violation=max(0.,float(np.max(bounds[:,0]-q)),float(np.max(q-bounds[:,1])))
                stats[name+'_violation_rad']=max(stats[name+'_violation_rad'],violation)
        # Dynamic furniture creates many floor/prop contacts unrelated to G1.
        # Filter their geometry IDs in bulk before constructing Python contact
        # views; still inspect every robot contact on every physics substep.
        geom_ids=self.data.contact.geom
        valid=np.flatnonzero(np.all(geom_ids>=0,axis=1))
        robot_contacts=valid[np.any(self.is_robot[geom_ids[valid]],axis=1)]
        for index in robot_contacts:
            contact=self.data.contact[int(index)]
            a,b=int(contact.geom1),int(contact.geom2)
            names=[self.names[a],self.names[b]]
            if any(n.startswith('g1_block_') for n in names): category='hand_block'
            elif self.is_robot[a] and self.is_robot[b]: category='self_contact'
            elif any('floor_' in n for n in names):
                category='floor_settling' if self.phase=='stand' else 'floor'
            else: category='robot_scene'
            depth=max(0.,-float(contact.dist))
            if depth>self.worst.get(category,{}).get('depth_m',0.):
                self.worst[category]=dict(depth_m=depth,phase=self.phase,
                                          time=float(self.data.time),geoms=names)

    def control(self, *args, **kwargs):
        self.sample()
        return self.original_control(*args, **kwargs)

    def __enter__(self):
        self.robot.control=self.control
        return self

    def __exit__(self, *args):
        self.robot.control=self.original_control


def validate(env,out,video):
    import mujoco
    from PIL import Image
    out.mkdir(parents=True,exist_ok=True)
    c=env.robots[0].composite_controller
    renderer=mujoco.Renderer(c.model,height=480,width=640)
    camera=mujoco.MjvCamera();camera_settings(camera,env)
    options=mujoco.MjvOption();options.geomgroup[0]=0
    writer=None
    if video:
        import imageio.v2 as imageio
        writer=imageio.get_writer(out/'dex3_pick_place.mp4',fps=25)
    report={'status':'failed','robot':'G1Dex3','hands':'Unitree Dex3-1',
            'native_env':env.__class__.__name__,'action_dim':env.action_dim,
            'phases':{},'peak_object_height':0.,'grasp_contact_steps':0}
    def save_frame(name):
        renderer.update_scene(c.data,camera=camera,scene_option=options)
        frame=renderer.render()
        Image.fromarray(frame).save(out/f'{name}.png')
        if name=='lift':
            detail=mujoco.MjvCamera()
            detail.lookat[:]=(c.data.xpos[c.model.body('robot0_right_shoulder_pitch_link').id]+
                              c.data.site_xpos[c.sites['right']])/2
            detail.distance=.9;detail.elevation=-18
            detail.azimuth=np.rad2deg(env.init_robot_base_ori_anchor[2])+45
            renderer.update_scene(c.data,camera=detail,scene_option=options)
            Image.fromarray(renderer.render()).save(out/'arm_lift_closeup.png')
    previous=None
    audit=ContactAudit(env)
    try:
        assert c.model.jnt_type[c.balance.free_id]==mujoco.mjtJoint.mjJNT_FREE
        assert not np.any(c.model.actuator_trnid[:,0]==c.balance.free_id)
        for side in ('left','right'):
            for part in ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow',
                         'wrist_roll','wrist_pitch','wrist_yaw'):
                g=c.model.geom(f'robot0_{side}_{part}_link_collision_0').id
                assert c.model.geom_contype[g] and c.model.geom_conaffinity[g], 'Missing arm collision'
        with audit:
            for step,(name,action) in enumerate(scripted_actions(env)):
                if previous is not None and previous!=name:
                    report['phases'][previous]=phase_state(env);save_frame(previous)
                    print(previous,json.dumps(report['phases'][previous],default=lambda x:x.tolist()),flush=True)
                previous=name
                audit.phase=name
                obs,reward,done,info=env.step(action)
                audit.sample()
                state=phase_state(env)
                assert np.isfinite(c.data.qpos).all(),'Nonfinite simulation state'
                assert state['position'][2]>.4,'Robot fell'
                assert np.max(np.abs(state['rpy'][:2]))<.6,'Robot lost balance'
                report['peak_object_height']=max(report['peak_object_height'],float(state['object'][2]))
                report['grasp_contact_steps']+=int(state['grasp_contact'])
                if writer is not None and step%2==0:
                    renderer.update_scene(c.data,camera=camera,scene_option=options)
                    writer.append_data(renderer.render())
        report['phases'][previous]=phase_state(env);save_frame(previous)
        report['success']=bool(env._check_success())
        report['final_reward']=float(reward)
        report['mujoco_warnings']=c.data.warning.number.copy()
        report['lift_height']=report['peak_object_height']-float(env.block_start[2])
        report['final_goal_error']=float(np.linalg.norm(state['object'][:2]-env.get_block_goal()[:2]))
        assert report['lift_height']>.07,'Object was not lifted'
        assert report['grasp_contact_steps']>25,'No sustained opposing finger contact'
        assert report['success'],'Object not released on target'
        assert not np.any(c.data.warning.number),'MuJoCo numerical warnings'
        for category in ('hand_block','self_contact','robot_scene'):
            assert audit.worst.get(category,{}).get('depth_m',0.)<.001, f'Excessive penetration: {category}'
        for side,stats in audit.arm_motion.items():
            assert stats['hardware_violation_rad']<np.deg2rad(.5), f'{side} exceeded hardware limits'
            assert stats['workspace_violation_rad']<np.deg2rad(2), f'{side} exceeded manipulation workspace'
        report['status']='passed'
    except BaseException as exc:
        report['error']=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        report['contact_audit']={'samples':audit.samples,'max_penetration':audit.worst,
                                 'manipulation_limit_m':.001}
        report['arm_motion']=audit.arm_motion
        renderer.close()
        if writer is not None:writer.close()
        (out/'report.json').write_text(json.dumps(report,indent=2,default=lambda x:x.tolist())+'\n')
    print(f'Validation passed: {out / "report.json"}',flush=True)


class KeyQueue:
    def __init__(self):
        self.lock=threading.Lock();self.keys=[]
    def callback(self,key):
        with self.lock:self.keys.append(key)
    def consume(self):
        with self.lock:keys,self.keys=self.keys,[]
        return keys


MOVE_KEYS={'I':(0,1),'K':(0,-1),'J':(1,1),'L':(1,-1),'U':(2,1),'O':(2,-1)}
TURN_KEYS={'T':(0,1),'G':(0,-1),'F':(1,1),'V':(1,-1),'C':(2,1),'B':(2,-1)}
ARM_KEYS=MOVE_KEYS.keys() | TURN_KEYS.keys()


def hand_key_delta(taps, held, dt, speed, turn_speed):
    """Immediate tap increments plus continuous motion, independent of OS repeat."""
    move=np.zeros(3);turn=np.zeros(3)
    for keys,continuous in ((taps,False),(set(held)-set(taps),True)):
        for key in keys:
            if key in MOVE_KEYS:
                axis,sign=MOVE_KEYS[key];move[axis]+=sign*(speed*dt if continuous else .015)
            elif key in TURN_KEYS:
                axis,sign=TURN_KEYS[key];turn[axis]+=sign*(turn_speed*dt if continuous else .06)
    return move,turn


class ManualArmTargets:
    """Keep reachable Cartesian targets, without accumulating rejected commands."""
    def __init__(self, controller):
        self.c=controller
        self.targets={}
        self.locked={s:True for s in ('right','left')}
        self.rejected=set()

    def clear(self):
        self.targets.clear();self.rejected.clear()

    def capture(self, side):
        c=self.c
        self.targets[side]=[c.data.site_xpos[c.sites[side]].copy(),
                            c.data.site_xmat[c.sites[side]].reshape(3,3).copy()]
        # Direct joint preparation / automatic motion may have changed posture.
        bounds=c.command_ranges[side]
        c.ik_seed[side]=np.clip(c.data.qpos[c.qids[side]],bounds[:,0]+.001,bounds[:,1]-.001)

    def toggle_orientation(self, side):
        if side not in self.targets:self.capture(side)
        self.locked[side]=not self.locked[side]
        self.targets[side][1]=self.c.data.site_xmat[self.c.sites[side]].reshape(3,3).copy()
        self.rejected.discard(side)

    def step(self, side, move=None, turn=None):
        from scipy.spatial.transform import Rotation
        c=self.c
        if side not in self.targets:self.capture(side)
        pos,rot=(value.copy() for value in self.targets[side])
        sid=c.sites[side]
        moving=move is not None and np.any(move)
        turning=turn is not None and np.any(turn)
        if moving:
            pos+=Rotation.from_euler('z',c.balance.state()['rpy'][2]).apply(move)
            # Bound tracking lag as well as IK error (e.g. a hand against a counter).
            offset=pos-c.data.site_xpos[sid]
            pos=c.data.site_xpos[sid]+offset*min(1.,.03/max(np.linalg.norm(offset),1e-12))
        if turning:
            if not self.locked[side]:
                rot=c.data.site_xmat[sid].reshape(3,3).copy();self.locked[side]=True
            rot=rot@Rotation.from_rotvec(turn).as_matrix()
            actual=Rotation.from_matrix(c.data.site_xmat[sid].reshape(3,3))
            offset=(actual.inv()*Rotation.from_matrix(rot)).as_rotvec()
            rot=(actual*Rotation.from_rotvec(offset*min(1.,.2/max(np.linalg.norm(offset),1e-12)))).as_matrix()
        q,error=c.solve_ik(side,pos,rot if self.locked[side] else None)
        if c.ik_status[side]['accepted']:
            self.targets[side]=[pos,rot]
            if moving or turning:self.rejected.discard(side)
        else:
            self.rejected.add(side)
        return q


def interactive(env,duration,hand_speed=.12,hand_turn_speed=.6):
    from g1_viewer import G1Viewer
    robot=env.robots[0];c=robot.composite_controller
    queue=KeyQueue();side='right';commands=dict(vx=0.,vy=0.,yaw_rate=0.,height=.75)
    joints={s:c.arm_neutral[s].copy() for s in ('right','left')}
    hands={s:np.zeros(7) for s in ('right','left')}
    manual=ManualArmTargets(c);auto=None;auto_kind=None;phase='';paused=False;started=time.monotonic()
    dt=1./env.control_freq
    print('当前模型：G1 29 关节 + 左右 Unitree Dex3-1 三指手（每手 7 关节）。\n'
          'W/S 前后，A/D 侧移，Q/E 转向，空格停止，X/Z 下蹲/站起。\n'
          '1 右手 / 2 左手；I/K 手向前后，J/L 左右，U/O 上下；N 张手 / M 闭手。\n'
          'T/G、F/V、C/B 分别调整手的滚转、俯仰、偏航；H 屈肘抬手准备；Y 锁定/放开手掌朝向。\n'
          'R 重置；P 执行练习块抓放；Esc 退出。行走点按后持续，空格停止。\n'
          f'手部点按移动 1.5 cm，长按连续移动（{hand_speed*100:g} cm/s）；转动长按 {hand_turn_speed:g} rad/s。\n'
          '启动后等待约 3 秒站稳；建议先按 H 准备，再操作手部。',flush=True)
    with G1Viewer(c.model,c.data,key_callback=queue.callback) as viewer:
        camera_settings(viewer.cam,env);viewer.opt.geomgroup[0]=0
        previous_root=c.data.xpos[c.balance.root].copy()
        while viewer.is_running():
            tick=time.monotonic()
            if duration is not None and tick-started>duration:break
            taps=[]
            for key in queue.consume():
                if key==256:return
                ch=chr(key) if 0<=key<256 else ''
                if auto is not None and ch and ch in 'WASDQE XZIKJLUOTGFVCBNMHY':
                    # Manual interruption keeps the current arm and hand targets.
                    for s in joints:
                        joints[s]=c.targets[s].copy()
                        hands[s]=c.targets[s+'_gripper'].copy()
                    commands.update(vx=0.,vy=0.,yaw_rate=0.,height=.75+c.goal[3])
                    auto=None;manual.clear()
                if ch in '12' and ch:side='right' if ch=='1' else 'left';print('当前控制',side,flush=True)
                directions={'W':('vx',.20),'S':('vx',-.2),'A':('vy',.18),'D':('vy',-.18),'Q':('yaw_rate',.3),'E':('yaw_rate',-.3)}
                if ch in directions:
                    auto=None;manual.clear();commands.update(vx=0.,vy=0.,yaw_rate=0.)
                    axis,value=directions[ch];commands[axis]=value
                elif ch==' ':auto=None;commands.update(vx=0.,vy=0.,yaw_rate=0.)
                elif ch in ('X','Z'):
                    auto=None;manual.clear();commands.update(vx=0.,vy=0.,yaw_rate=0.,height=.55 if ch=='X' else .75)
                elif ch in ('R','P'):
                    with viewer.lock():env.reset()
                    robot=env.robots[0];c=robot.composite_controller
                    joints={s:c.arm_neutral[s].copy() for s in ('right','left')};hands={s:np.zeros(7) for s in joints}
                    commands.update(vx=0.,vy=0.,yaw_rate=0.,height=.75);manual=ManualArmTargets(c);paused=False
                    taps.clear();viewer.held_keys.clear()
                    auto=scripted_actions(env) if ch=='P' and hasattr(env,'block_start') else None
                    auto_kind='demo';phase='stand'
                elif ch=='H' and not paused:
                    commands.update(vx=0.,vy=0.,yaw_rate=0.);manual.clear()
                    taps.clear();viewer.held_keys.clear()
                    auto=prepare_arm_actions(env,side,joints,hands,commands['height'])
                    auto_kind='prepare';phase='fold'
                    print('屈肘抬手准备：',side,flush=True)
                elif ch=='Y':
                    manual.toggle_orientation(side)
                    print('手掌朝向：','锁定' if manual.locked[side] else '自由（平移时允许调整朝向）',flush=True)
                elif ch in ('N','M'):
                    auto=None;hands[side]=c.hand_pose(side,float(ch=='M'))
                elif ch in ARM_KEYS:taps.append(ch)
            if not paused:
                if auto is not None:
                    try:phase,action=next(auto)
                    except UnreachableTarget as exc:
                        print('目标超出当前手臂工作范围，已停止自动动作：',exc,flush=True)
                        action=c.goal.copy();auto=None;manual.clear()
                        for s in joints:joints[s]=c.targets[s].copy();hands[s]=c.targets[s+'_gripper'].copy()
                    except StopIteration:
                        print('抓放任务成功:' if auto_kind=='demo' else '抬手准备完成，可手动操作。',
                              env._check_success() if auto_kind=='demo' else '',flush=True)
                        action=c.goal.copy();auto=None;manual.clear()
                        for s in joints:joints[s]=c.targets[s].copy();hands[s]=c.targets[s+'_gripper'].copy()
                else:
                    held={chr(k) for k in viewer.held_keys if 0<=k<256} & ARM_KEYS
                    move,turn=hand_key_delta(taps,held,dt,hand_speed,hand_turn_speed)
                    if taps or held:
                        commands.update(vx=0.,vy=0.,yaw_rate=0.)
                        joints[side]=manual.step(side,move,turn)
                    for s in list(manual.targets):
                        if s!=side or not (taps or held):joints[s]=manual.step(s)
                    action=robot.create_action(**commands,right_arm=joints['right'],left_arm=joints['left'],
                                               right_hand=hands['right'],left_hand=hands['left'])
                env.step(action)
                state=c.balance.state()
                violation=c.arm_limit_violation()
                if violation:
                    paused=True;auto=None
                    print('手臂实际角度超出工作范围，已暂停；按 R 重置：',violation,flush=True)
                if state['position'][2]<.35 or np.max(np.abs(state['rpy'][:2]))>.8:
                    paused=True;print('机器人失稳，按 R 重置。',flush=True)
            root=c.data.xpos[c.balance.root].copy()
            with viewer.lock():viewer.cam.lookat[:]+=root-previous_root
            previous_root=root
            viewer.status=f'Active hand: {side.upper()}  |  height: {commands["height"]:.2f} m'
            viewer.status+='  |  orientation: '+('LOCKED' if manual.locked[side] else 'FREE')
            if auto is not None:viewer.status+=f'  |  {auto_kind}: {phase}'
            if side in manual.rejected:
                viewer.status+='  |  TARGET REJECTED: try H / Y / reverse'
            viewer.sync();time.sleep(max(0.,dt-(time.monotonic()-tick)))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env',default='G1Dex3PickPlace')
    parser.add_argument('--layout',type=int,default=1);parser.add_argument('--style',type=int,default=1)
    parser.add_argument('--seed',type=int,default=0);parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--validate',action='store_true');parser.add_argument('--video',action='store_true')
    parser.add_argument('--duration',type=float)
    parser.add_argument('--hand-speed',type=float,default=.12,help='Held translation speed in m/s of simulation time')
    parser.add_argument('--hand-turn-speed',type=float,default=.6,help='Held rotation speed in rad/s of simulation time')
    parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parent/'g1-dex3-test')
    args=parser.parse_args(argv)
    if not (np.isfinite(args.hand_speed) and args.hand_speed>0 and
            np.isfinite(args.hand_turn_speed) and args.hand_turn_speed>0):
        parser.error('hand speeds must be finite and positive')
    os.environ['MUJOCO_GL']='egl' if args.validate else 'glfw'
    if args.validate:os.environ['PYOPENGL_PLATFORM']='egl'
    else:os.environ.pop('PYOPENGL_PLATFORM',None)
    import robosuite
    import robocasa
    env=robosuite.make(args.env,robots='G1Dex3',layout_ids=args.layout,style_ids=args.style,seed=args.seed,
                      controller_configs={'type':'G1_AMO_DEX3','body_parts':{},'device':args.device},
                      control_freq=50,horizon=10000,has_renderer=False,has_offscreen_renderer=False,
                      use_camera_obs=False,initialization_noise=None)
    try:
        env.reset();env.hard_reset=False
        if args.validate:
            if not hasattr(env,'block_start'):raise ValueError('--validate requires G1Dex3PickPlace')
            validate(env,args.output_dir,args.video)
        else:interactive(env,args.duration,args.hand_speed,args.hand_turn_speed)
    finally:env.close()


if __name__=='__main__':main()
