"""Use the installed SONIC PICO manager with RoboCasa's feedback port.

Keep the upstream source untouched. Own only the RoboticsServiceProcess started
by this launcher; reuse an existing service instead of spawning a duplicate.
"""
import argparse
import importlib.util
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace


def analog_finger_data(hand, trigger, grip):
    """Continuous Dex3 closure from either controller squeeze input.

    The installed manager only checks trigger > .5 and ignores grip. Retain
    its full-hand (middle) gesture, but supply its IK with a true 0..1 value.
    """
    import numpy as np
    values = np.asarray([trigger, grip], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite PICO hand trigger/grip')
    closure = float(np.clip(values, 0., 1.).max())
    fingertips = np.zeros((25, 4, 4))
    fingertips[4, 0, 3] = 1.  # Thumb reference in the installed IK convention.
    fingertips[14, 0, 3] = closure
    return fingertips


def pace_manager_state(manager, frequency=50, clock=time.monotonic, sleep=time.sleep):
    """Cap every manager iteration, including OFF / POSE_PAUSE / early returns.

    Upstream only sleeps inside the active streamers. Its unconditional state
    publication is the shared loop boundary. Delay there, without dropping any
    recording/abort edges or changing the upstream command/pose wire format.
    """
    pack = manager.pack_pose_message
    last = None

    def paced_pack(pose_data, topic='pose', version=3):
        nonlocal last
        if topic == 'manager_state':
            now = clock()
            if last is not None:
                delay = last + 1. / frequency - now
                if delay > 0:
                    sleep(delay)
            last = clock()  # No catch-up bursts after a slow iteration.
        return pack(pose_data, topic=topic, version=version)

    manager.pack_pose_message = paced_pack


def install_menu_toggle(manager):
    """Turn the installed manager's hold-to-pause input into a tap toggle.

    Only POSE and POSE_PAUSE accept Menu. Track the published mode so a Menu
    press in another mode cannot leave a pause latched for the next POSE entry.
    The manager's mode 4 wire protocol and upstream source stay unchanged.
    """
    read_inputs = manager.get_controller_inputs
    pack = manager.pack_pose_message
    pose = manager.StreamMode.POSE.value
    paused = manager.StreamMode.POSE_PAUSE.value
    mode = None
    physical_down = False
    pause_latched = False

    def toggled_inputs():
        nonlocal physical_down, pause_latched
        menu, *other = read_inputs()
        down = bool(menu)
        if mode in (pose, paused) and down and not physical_down:
            pause_latched = not pause_latched
        physical_down = down
        return (pause_latched, *other)

    def track_mode(data, topic='pose', version=3):
        nonlocal mode, pause_latched
        if topic == 'manager_state':
            mode = int(data['stream_mode'][0])
            if mode not in (pose, paused):
                pause_latched = False
        return pack(data, topic=topic, version=version)

    manager.get_controller_inputs = toggled_inputs
    manager.pack_pose_message = track_mode


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sonic-root',type=Path,required=True)
    parser.add_argument('--port',type=int,default=15556)
    parser.add_argument('--feedback-port',type=int,default=15557)
    parser.add_argument('--scene-reset-request', type=Path,
                        help='Local simulator reset request file for right-stick long press')
    parser.add_argument('--trace-file',type=Path,help='Optional SDK/pose/send timing JSONL')
    parser.add_argument('--hand-input-log',type=Path,help='Record controller squeeze values and generated hand targets')
    parser.add_argument('--pose-alignment-log',type=Path,help='Read-only SDK/reference torso alignment JSONL')
    parser.add_argument('--pico-pitch-mode', choices=('calibrated', 'upstream'), default='upstream')
    args=parser.parse_args()
    # Fail before attaching to the headset SDK if another sender owns the port.
    from g1_sonic_instances import check_pico_port
    check_pico_port(args.port)
    from g1_pico_sdk_clients import check_pico_sdk_clients
    check_pico_sdk_clients()
    args.sonic_root=args.sonic_root.resolve()
    os.chdir(args.sonic_root)
    sys.path.insert(0,str(args.sonic_root))
    path=args.sonic_root/'gear_sonic/scripts/pico_manager_thread_server.py'
    spec=importlib.util.spec_from_file_location('sonic_pico_manager',path)
    manager=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=manager
    spec.loader.exec_module(manager)
    manager.generate_finger_data = analog_finger_data
    print('Dex3 hand input: analog max(trigger, grip), full-hand closure', flush=True)
    hand_log = open(args.hand_input_log, 'w', buffering=1) if args.hand_input_log else None
    if hand_log:
        import json
        previous_compute = manager.compute_hand_joints_from_inputs
        last_hand_log = [0.]

        def compute_and_log(left_solver, right_solver, left_trigger, left_grip, right_trigger, right_grip):
            left, right = previous_compute(left_solver, right_solver, left_trigger, left_grip, right_trigger, right_grip)
            now = time.monotonic()
            if now-last_hand_log[0] >= .1:
                hand_log.write(json.dumps({'unix_s': time.time(), 'left_trigger': float(left_trigger),
                    'left_grip': float(left_grip), 'right_trigger': float(right_trigger),
                    'right_grip': float(right_grip), 'left_target': left.reshape(-1).tolist(),
                    'right_target': right.reshape(-1).tolist()})+'\n')
                last_hand_log[0] = now
            return left, right

        manager.compute_hand_joints_from_inputs = compute_and_log
    pace_manager_state(manager)
    install_menu_toggle(manager)
    print('PICO 左 Menu：POSE 模式点按暂停；仿真端同步冻结 token、策略与物理，再点按恢复。', flush=True)
    if args.scene_reset_request is not None:
        from g1_pico_scene_reset import install_scene_reset
        install_scene_reset(manager, args.scene_reset_request)
        print('PICO 场景重置按键：按住右手柄摇杆 1 秒；未保存片段自动丢弃，松开后可再次触发。', flush=True)
    from g1_pico_pitch import install_pitch_alignment
    pitch_alignment = install_pitch_alignment(manager, args.pico_pitch_mode)
    print(f'PICO full-body pitch mode: {pitch_alignment.mode}', flush=True)
    from g1_pico_tracking_guard import install_tracking_guard
    install_tracking_guard(manager)
    print('PICO 身体追踪检查已启用：站直并恢复有效追踪后，四键才会标定启动。', flush=True)
    alignment = None
    if args.pose_alignment_log:
        from g1_pose_alignment import install_alignment_log
        alignment = install_alignment_log(manager, args.pose_alignment_log)
        print(f'Pose alignment diagnostics: {args.pose_alignment_log}', flush=True)
    trace=None
    if args.trace_file:
        from g1_pose_trace import install_pico_trace
        trace=install_pico_trace(manager,args.trace_file)
        print(f'Pose timing trace: {args.trace_file}',flush=True)
    owned=[]

    def launch_service(command,*pos,**kw):
        if command!=['bash','/opt/apps/roboticsservice/runService.sh']:
            return subprocess.Popen(command,*pos,**kw)
        for entry in Path('/proc').iterdir():
            if not entry.name.isdecimal():continue
            try:argv=(entry/'cmdline').read_bytes().split(b'\0')
            except OSError:continue
            if argv and Path(os.fsdecode(argv[0])).name=='RoboticsServiceProcess':
                print(f'Reusing XRoboToolkit PC service PID {entry.name}',flush=True)
                return None
        service=Path('/opt/apps/roboticsservice')
        env=os.environ.copy()
        env['LD_LIBRARY_PATH']=':'.join([str(service),str(service/'lib'),
            str(service/'SDK/x64'),env.get('LD_LIBRARY_PATH','')])
        env['QT_PLUGIN_PATH']=str(service/'plugins')
        env['QT_QML_PATH']=str(service/'qml')
        process=subprocess.Popen([str(service/'RoboticsServiceProcess')],cwd=service,env=env)
        owned.append(process)
        print(f'Started XRoboToolkit PC service PID {process.pid}',flush=True)
        return process

    manager.subprocess=SimpleNamespace(Popen=launch_service)
    def stop(signum,frame):raise SystemExit(0)
    signal.signal(signal.SIGTERM,stop)
    try:
        print(f'PICO -> SONIC tcp://127.0.0.1:{args.port}; robot feedback :{args.feedback_port}',flush=True)
        print('PICO manager loop capped at 50 Hz, including idle/paused modes',flush=True)
        manager.run_pico_manager(port=args.port,zmq_feedback_host='127.0.0.1',
                                 zmq_feedback_port=args.feedback_port)
    finally:
        if hand_log is not None:hand_log.close()
        if trace is not None:trace.close()
        if alignment is not None:alignment.close()
        for process in owned:
            if process.poll() is None:
                process.terminate()
                try:process.wait(timeout=2)
                except subprocess.TimeoutExpired:process.kill();process.wait()


if __name__=='__main__':main()
