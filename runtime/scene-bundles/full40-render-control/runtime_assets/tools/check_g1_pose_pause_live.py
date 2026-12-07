"""Headless Menu pause integration check with synthetic input and real SONIC.

Uses real MuJoCo physics, ONNX policy and DDS on isolated ZMQ ports. It does
not initialize the XRoboToolkit SDK or connect a headset. Refuses to run if
another SONIC/DDS policy is present; never terminates existing processes.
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

HERE = Path(__file__).resolve().parent
ROOT = Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl')


def ensure_dds_unused():
    for entry in Path('/proc').iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            names = [Path(a.decode(errors='replace')).name
                     for a in (entry / 'cmdline').read_bytes().split(b'\0') if a]
        except OSError:
            continue
        if names and (names[0] == 'g1_deploy_onnx_ref' or 'run_sim_loop.py' in names):
            raise RuntimeError(f'DDS occupied by PID {entry.name}; no process was changed')


def publisher(args):
    """Same packet types as PICO; mode 4 emits manager heartbeat but no pose."""
    sys.path.insert(0, str(args.sonic_root))
    import torch
    import zmq
    from gear_sonic.scripts.pico_manager_thread_server import (
        init_hand_ik_solvers, compute_hand_joints_from_inputs, process_smpl_joints)
    from gear_sonic.utils.teleop.zmq.zmq_planner_sender import (
        build_command_message, build_planner_message, pack_pose_message)

    os.chdir(args.sonic_root)
    left, right = init_hand_ik_solvers()
    lh, rh = compute_hand_joints_from_inputs(left, right, 0., 0., 0., 0.)
    body = torch.zeros((1, 69)); body[0, 47] = -1.25; body[0, 50] = 1.25
    smpl = process_smpl_joints(body, torch.zeros((1, 3)), torch.zeros((1, 3)))
    context = zmq.Context(); pub = context.socket(zmq.PUB)
    pub.bind(f'tcp://127.0.0.1:{args.port}')
    cfg = {'mode': 2}; frame = 0; last_command = 0.
    print('SYNTHETIC_PUBLISHER_READY', flush=True)
    try:
        while True:
            if select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline()
                if not line:
                    break
                cfg.update(json.loads(line))
            now = time.monotonic(); mode = cfg['mode']
            if now - last_command > .2:
                pub.send(build_command_message(cfg.get('start', False),
                                               cfg.get('stop', False), mode == 2))
                last_command = now
            if mode == 1:
                pub.send(pack_pose_message({
                    'smpl_pose': np.repeat(smpl['smpl_pose'].numpy()[:, :63].reshape(1, 21, 3), 5, axis=0).astype('f4'),
                    'smpl_joints': np.repeat(smpl['smpl_joints_local'].numpy(), 5, axis=0).astype('f4'),
                    'body_quat_w': np.repeat(smpl['global_orient_quat'].numpy(), 5, axis=0).astype('f4'),
                    'joint_pos': np.zeros((5, 29), dtype='f4'),
                    'joint_vel': np.zeros((5, 29), dtype='f4'),
                    'frame_index': np.arange(frame, frame + 5, dtype='i8'),
                    'left_hand_joints': lh.astype('f4'),
                    'right_hand_joints': rh.astype('f4'),
                    'vr_position': np.array(cfg['positions'], dtype='f4'),
                    'vr_orientation': np.array(cfg['orientations'], dtype='f4'),
                }))
                frame += 1
            elif mode == 2:
                pub.send(build_planner_message(0, [0, 0, 0], [1, 0, 0],
                    left_hand_position=lh.tolist(), right_hand_position=rh.tolist(),
                    vr_3pt_position=cfg.get('positions'),
                    vr_3pt_orientation=cfg.get('orientations')))
            pub.send(pack_pose_message({
                'stream_mode': np.array([mode], dtype='i4'),
                'toggle_data_collection': np.array([False]),
                'toggle_data_abort': np.array([False]),
            }, topic='manager_state'))
            time.sleep(.02)
    finally:
        pub.close(0); context.term()


def test(args):
    ensure_dds_unused()
    os.environ['MUJOCO_GL'] = 'egl'; os.environ['PYOPENGL_PLATFORM'] = 'egl'
    import robosuite
    import robocasa  # Register environment.
    from scipy.spatial.transform import Rotation
    from g1_sonic_demo import SonicProcess, initialize_pose, check_state, SceneReset, TeleopStopped

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {'status': 'failed', 'input': 'synthetic; no PICO or XRoboToolkit connection',
              'real_components': ['MuJoCo', 'RoboCasa G1', 'SONIC ONNX', 'DDS'],
              'ports': [args.port, args.feedback_port], 'headless': True}
    sender = env = sonic = None
    log = open(args.output_dir / 'publisher.log', 'w')
    try:
        sender = subprocess.Popen([str(args.sonic_root / '.venv_teleop/bin/python'), '-u',
            __file__, '--publisher', '--sonic-root', str(args.sonic_root), '--port', str(args.port)],
            stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, text=True)

        def update(**values):
            assert sender.poll() is None, 'Synthetic publisher exited; see publisher.log'
            sender.stdin.write(json.dumps(values) + '\n'); sender.stdin.flush()

        deadline = time.monotonic() + 60
        while 'SYNTHETIC_PUBLISHER_READY' not in (args.output_dir / 'publisher.log').read_text():
            if sender.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError('Synthetic publisher not ready; see publisher.log')
            time.sleep(.05)
        env = robosuite.make('G1Dex3PickPlace', robots='G1Dex3', layout_ids=1, style_ids=1, seed=0,
            controller_configs={'type': 'G1_SONIC_DEX3', 'body_parts': {}, 'sonic_root': str(args.sonic_root)},
            control_freq=50, horizon=100000, has_renderer=False, has_offscreen_renderer=False,
            use_camera_obs=False, initialization_noise=None)
        env.reset(); env.hard_reset = False; initialize_pose(env, .3)
        c = env.robots[0].composite_controller
        ensure_dds_unused()
        sonic = SonicProcess(args.sonic_root, args.output_dir, 'zmq_manager', teleop=True,
                             zmq_port=args.port, feedback_port=args.feedback_port, tracking_loss='stop')
        update(start=True)
        sonic.activate(c, timeout=60)
        update(start=False)
        action = np.zeros(32)

        def steps(count):
            for _ in range(count):
                env.step(action); check_state(c)

        steps(250)
        root = c.balance.root; root_rot = c.data.xmat[root].reshape(3, 3); poses = []
        for name, offset in [('left_wrist_yaw_link', [.18, -.025, 0]),
                             ('right_wrist_yaw_link', [.18, .025, 0])]:
            body = c.model.body('robot0_' + name).id
            rot = c.data.xmat[body].reshape(3, 3)
            poses.append(np.r_[root_rot.T @ (c.data.xpos[body] + rot @ offset - c.data.xpos[root]),
                Rotation.from_matrix(root_rot.T @ rot).as_quat(scalar_first=True)])
        poses.append(np.array([0, 0, .4, 1, 0, 0, 0])); poses = np.array(poses)
        update(mode=1, positions=poses[:, :3].ravel().tolist(), orientations=poses[:, 3:].ravel().tolist())
        steps(150)
        assert int(sonic.teleop_status[5]) == 1 and sonic.teleop_status[1] < .1
        report['before_pause'] = check_state(c)
        exchanges = []
        original_exchange = sonic._exchange_once

        def observed_exchange(*a, **kw):
            result = original_exchange(*a, **kw)
            exchanges.append((time.monotonic(), int(result[218])))
            return result

        sonic._exchange_once = observed_exchange
        baseline = {}; pause_samples = []; resume_calls = []

        def observe_pause():
            baseline.update(wall=time.monotonic(), sim_time=float(c.data.time))

        sonic.on_pose_pause = observe_pause
        sonic.on_pose_resume = lambda: resume_calls.append(time.monotonic())
        anchor_before = sonic.wall_anchor
        update(mode=4)
        deadline = time.monotonic() + 5
        while not sonic.pose_pauses:
            env.step(action)
            if time.monotonic() > deadline:
                raise TimeoutError('Menu mode 4 was not received')
        first = sonic.pose_pauses[0]
        while time.monotonic() - baseline['wall'] < 2.25:
            env.step(action); check_state(c)
            assert int(sonic.teleop_status[5]) == 4, 'Native pause ended without a release'
            assert not first['resumed']
            pause_samples.append(time.monotonic())
        assert c.data.time > baseline['sim_time'], 'Physics time stopped during native Menu pause'
        pause_sim_time = float(c.data.time) - baseline['sim_time']
        update(mode=1)
        deadline = time.monotonic() + 5
        while not first['resumed']:
            env.step(action)
            if time.monotonic() > deadline:
                raise TimeoutError('Menu release failed to resume')
        assert first['resumed'] and first['wait_seconds'] >= 2.25
        assert len(pause_samples) > 10
        assert len(resume_calls) == 1
        hold_exchanges = [seq for wall, seq in exchanges
                         if baseline['wall'] <= wall <= pause_samples[-1]]
        assert max(hold_exchanges) > min(hold_exchanges), 'DDS motor updates stopped during hold'
        assert sonic.wall_anchor == anchor_before, 'Native pause shifted the physics pacing clock'
        steps(50)
        behind = time.monotonic() - (sonic.wall_anchor + c.data.time - sonic.sim_anchor)
        assert behind < .25, f'Resume caused simulation lag: {behind}'
        report['pause_resume'] = dict(pause_entry_callbacks=1, resume_callbacks=len(resume_calls),
            pause_samples=len(pause_samples),
            hold_sim_time_s=pause_sim_time, physics_continued=True,
            native_control_clock_unchanged=True,
            dds_sequence_progress=max(hold_exchanges) - min(hold_exchanges),
            lag_after_resume_s=behind, state=check_state(c))
        print('Native Menu pause kept physics and DDS running; same-scene resume passed', flush=True)

        reset_calls = []
        def request_reset():
            reset_calls.append(float(c.data.time))
            raise SceneReset('synthetic R while Menu held')
        sonic.on_pose_pause = request_reset
        update(mode=4)
        try:
            steps(50)
        except SceneReset:
            report['reset_callback_interrupts_pause'] = len(reset_calls) == 1
        else:
            raise AssertionError('R callback did not interrupt Menu hold')
        # Exercise the remaining stop path without recreating the costly model;
        # the real launcher rebuilds its environment after SceneReset.
        sonic.on_pose_pause = None
        update(mode=1)
        deadline = time.monotonic() + 5
        while sonic._native_pose_pause is not None:
            env.step(action)
            if time.monotonic() > deadline:
                raise TimeoutError('Synthetic scene did not leave its interrupted pause')
        stop_started = None
        def request_stop():
            nonlocal stop_started
            stop_started = time.monotonic(); update(stop=True)
        sonic.on_pose_pause = request_stop
        update(mode=4)
        deadline = time.monotonic() + 5
        try:
            while True:
                env.step(action)
                if time.monotonic() > deadline or (stop_started is not None
                        and time.monotonic() - stop_started > 2):
                    raise TimeoutError('Remote stop ignored while paused')
        except TeleopStopped as exc:
            assert str(exc) == 'Remote stop received', str(exc)
            assert stop_started is not None
            report['remote_stop_interrupts_pause'] = True
            report['remote_stop_delay_s'] = time.monotonic() - stop_started
        assert not np.any(c.data.warning.number), 'MuJoCo numerical warning'
        report.update(status='passed', pose_pauses=sonic.pose_pauses,
                      warning_counts=c.data.warning.number.copy())
    except BaseException as exc:
        report['error'] = repr(exc)
        raise
    finally:
        if sonic:
            report['pose_pauses'] = sonic.pose_pauses
            sonic.close()
        if env:
            env.close()
        if sender and sender.poll() is None:
            sender.terminate()
            try:
                sender.wait(timeout=3)
            except subprocess.TimeoutExpired:
                sender.kill(); sender.wait()
        log.close()
        (args.output_dir / 'report.json').write_text(json.dumps(report, indent=2, default=lambda a: a.tolist()))
    print('PASS:', args.output_dir / 'report.json', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publisher', action='store_true')
    parser.add_argument('--sonic-root', type=Path, default=ROOT)
    parser.add_argument('--port', type=int, default=16656)
    parser.add_argument('--feedback-port', type=int, default=16657)
    parser.add_argument('--output-dir', type=Path, default=HERE / 'g1-tactile-test/menu-pause-live-01')
    args = parser.parse_args()
    if args.publisher:
        publisher(args)
    else:
        test(args)
