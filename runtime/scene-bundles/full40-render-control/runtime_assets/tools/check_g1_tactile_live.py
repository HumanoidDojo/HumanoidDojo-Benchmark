"""Read-only integration check: run alongside run_g1_sonic.sh --publish-data.

Requires the SONIC data-collection Python. Does not start or command a real robot.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import subprocess
import signal

import numpy as np

from g1_sonic_data_exporter import ROOT, collector_class, extended_schema
from g1_tactile import PREFIX


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sonic-root', type=Path, default=ROOT)
    parser.add_argument('--layout', type=int, default=1)
    parser.add_argument('--style', type=int, default=1)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--launch-sim', action='store_true', help='Run the local loopback-only RoboCasa simulation for this test')
    parser.add_argument('--gui', action='store_true', help='Exercise the actual GLFW window together with the capture camera')
    parser.add_argument('--teleop', action='store_true', help='Launch a synthetic PICO protocol sender and exercise the real ZMQ teleop/DDS path')
    parser.add_argument('--interrupt-stream', action='store_true', help='After a successful episode, interrupt teleop and check capture rejection and stop notification')
    parser.add_argument('--single-camera', action='store_true', help='Check the optional primary-camera-only mode')
    parser.add_argument('--port-base', type=int, default=15555, help='First of four local test ports')
    parser.add_argument('--frames', type=int, default=120)
    parser.add_argument('--min-camera-fps', type=float, default=0, help='Minimum distinct camera frames/s in the saved episode')
    args = parser.parse_args()
    if args.teleop and not args.launch_sim:
        parser.error('--teleop requires --launch-sim')
    if args.interrupt_stream and not args.teleop:
        parser.error('--interrupt-stream requires --teleop')
    if args.output_dir.exists():
        parser.error('Use a new output directory')
    sys.path.insert(0, str(args.sonic_root))
    import gear_sonic.scripts.run_data_exporter as native
    model = native.get_g1_robot_model()
    process = None; log = None; sender = None; sender_log = None
    sim_output = args.output_dir.with_name(args.output_dir.name + '-simulation')
    try:
        if args.launch_sim:
            sim_output.mkdir(parents=True, exist_ok=False)
            log = open(sim_output / 'console.log', 'w')
            if args.teleop:
                sender_log = open(sim_output / 'publisher.log', 'w')
                sender = subprocess.Popen([str(args.sonic_root / '.venv_teleop/bin/python'), '-u',
                    str(Path(__file__).parent / 'check_g1_sonic_teleop.py'), '--publisher',
                    '--sonic-root', str(args.sonic_root), '--output-dir', str(sim_output),
                    '--port', str(args.port_base + 1), '--feedback-port', str(args.port_base + 2)],
                    stdin=subprocess.PIPE, stdout=sender_log, stderr=subprocess.STDOUT, text=True)
                sender.stdin.write('{"start":true}\n'); sender.stdin.flush()
            process = subprocess.Popen([str(Path(__file__).parent / 'run_g1_sonic.sh'),
                '--sonic-root', str(args.sonic_root), '--duration', '12',
                '--layout', str(args.layout), '--style', str(args.style),
                '--publish-data', '--output-dir', str(sim_output)] + ([] if args.gui else ['--headless'])
                + ['--capture-camera-port', str(args.port_base), '--zmq-port', str(args.port_base + 1),
                   '--feedback-port', str(args.port_base + 2), '--tactile-port', str(args.port_base + 3)]
                + (['--teleop-source', 'external', '--wait-timeout', '60'] if args.teleop else [])
                + (['--tracking-loss','stop'] if args.interrupt_stream else [])
                + (['--no-capture-wrist-cameras'] if args.single_camera else []),
                stdout=log, stderr=subprocess.STDOUT)
        def interrupt():
            sender.stdin.write('{"pause":true}\n');sender.stdin.flush()
        report = collect(native, model, args.output_dir, wrist_cameras=not args.single_camera,
                         interrupt_stream=interrupt if args.interrupt_stream else None,
                         port_base=args.port_base, target_frames=args.frames)
        if process:
            assert process.wait(timeout=30) == 0, f'Simulation failed; see {sim_output}'
            physics = json.loads((sim_output / 'report.json').read_text())
            provenance = json.loads((sim_output / 'provenance.json').read_text())
            assert provenance['layout'] == args.layout and provenance['style'] == args.style
            report.update(layout=args.layout, style=args.style)
            assert physics['status'] == ('stopped' if args.interrupt_stream else 'passed')
            report['joint_protection'] = physics['joint_protection']
            assert report['joint_protection']['mode'] == 'sonic_native'
            assert not report['joint_protection']['demonstration_workspace']
            assert physics['arm_limit_brakes'] == physics['arm_target_clips'] == 0
            if args.interrupt_stream:
                assert 'tracking stream lost' in physics['reason']
            report['max_physics_lag_s'] = physics['max_gui_physics_lag_s']
            report['capture_queue_drops'] = physics['capture_queue_drops']
            report['capture_camera_frames'] = physics['capture_camera_frames']
            report['capture_camera_budget_skips'] = physics['capture_camera_budget_skips']
            report['gui_enabled'] = args.gui
            report['teleop_protocol_enabled'] = args.teleop
            report['stage_timing'] = physics['stage_timing']
            if args.gui:
                assert physics['stage_timing']['viewer_draw']['count'] > 30
                report['camera_preview'] = physics['camera_preview']
                assert report['camera_preview']['layout'] == 'single_window'
                assert set(report['camera_preview']['draws']) == {'ego_view', 'left_wrist', 'right_wrist'}
                assert all(n > 30 for n in report['camera_preview']['draws'].values())
                assert report['camera_preview']['source'] == ('capture_rgb+local_renderer' if args.single_camera else 'capture_rgb')
        if report['camera_distinct_fps'] < args.min_camera_fps:
            report.update(status='failed', reason=f'Distinct camera FPS below {args.min_camera_fps}')
        (args.output_dir / 'integration_report.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        assert report['camera_distinct_fps'] >= args.min_camera_fps, report['camera_distinct_fps']
    finally:
        if process and process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait()
        if log:
            log.close()
        if sender:
            sender.terminate()
            try: sender.wait(timeout=5)
            except subprocess.TimeoutExpired: sender.kill(); sender.wait()
            sender.stdin.close()
        if sender_log:
            sender_log.close()


def collect(native, model, output_dir, wrist_cameras=True, interrupt_stream=None,
            port_base=15555, target_frames=120):
    features, modality = extended_schema(native, model, 16, wrist_cameras=wrist_cameras)
    print('Waiting for live SONIC robot_config / camera / tactile...', flush=True)
    config = native.poll_robot_config_zmq('127.0.0.1', port_base + 2, 90)
    exporter = native.Gr00tDataExporter.create(save_root=output_dir, fps=50,
        features=features, modality_config=modality, task='live RoboCasa capture validation',
        script_config={**config, 'test': True})
    collector = collector_class(native)(camera_host='127.0.0.1', camera_port=port_base,
        data_exporter=exporter, robot_model=model, frequency=50,
        sonic_data_zmq_port=port_base + 1, state_zmq_port=port_base + 2,
        tactile_endpoint=f'tcp://127.0.0.1:{port_base + 3}', tactile_source='mujoco_contact')
    frames = 0; start = time.monotonic(); interruption_report = None
    try:
        while frames < target_frames:
            t0 = time.monotonic()
            if t0 - start > 60:
                raise TimeoutError(f'Only received {frames} frames from live streams')
            collector._poll_state_zmq(); collector._poll_sonic_zmq_messages()
            message = collector._image_subscriber.read()
            if message is not None:
                collector.latest_image_msg = message
            if collector.latest_image_msg and collector.latest_proprio_msg and collector.packets:
                if collector._episode_state.get_state() == collector._episode_state.IDLE:
                    collector._manager_toggle_dc = True; collector._check_recording_commands()
                collector._add_data_frame()
                frames = exporter.episode_buffer['size']
            time.sleep(max(0., .02 - (time.monotonic() - t0)))
        collector._manager_toggle_dc = True; collector._check_recording_commands()
        collector._add_data_frame()
        if interrupt_stream:
            deadline=time.monotonic()+15
            interrupted=False;recording_started=False
            while time.monotonic()<deadline:
                before=time.monotonic()
                collector._poll_state_zmq();collector._poll_sonic_zmq_messages()
                message=collector._image_subscriber.read()
                if message is not None:collector.latest_image_msg=message
                if not recording_started:
                    collector._manager_toggle_dc=True;collector._check_recording_commands()
                    recording_started=collector._episode_state.get_state()==collector._episode_state.RECORDING
                collector._add_data_frame()
                if exporter.episode_buffer['size']>=20 and not interrupted:
                    interrupt_stream();interrupted=True
                if collector.simulation_state=='stopped':break
                time.sleep(max(0.,.02-(time.monotonic()-before)))
            assert interrupted and collector.simulation_state=='stopped','Stop notification not received'
            assert exporter.meta.total_episodes==2
            assert exporter.meta.info['discarded_episode_indices']==[1]
            assert collector._episode_state.get_state()==collector._episode_state.IDLE
            assert exporter.episode_buffer['size']==0
            interruption_report=dict(stop_notification_received=True,interrupted_episode_discarded=True,
                                     no_automatic_resume=True)
    finally:
        collector.save_and_cleanup()
    import pyarrow.parquet as pq
    import av
    rows = pq.read_table(sorted(output_dir.glob('data/**/*.parquet'))[0]).to_pydict()
    valid = np.array(rows[PREFIX + 'valid'])
    assert valid.all(), valid.mean()
    assert np.array(rows[PREFIX + 'sim_link_valid']).mean() > .9
    assert set(np.array(rows[PREFIX + 'source']).ravel()) == {1}
    assert np.array(rows[PREFIX + 'sensor_present']).sum() == 0
    assert np.isfinite(np.array(rows[PREFIX + 'sim_force_world_N'])).all()
    assert len(rows['observation.state'][0]) == 43
    assert np.ptp(np.array(rows['observation.state']), axis=0).max() > .001
    stamps = np.array(rows['observation.capture.camera_capture_unix_s']).ravel()
    assert len(set(stamps)) >= 10  # Genuine streamed frames, not one repeated placeholder.
    camera_names = ['ego_view', 'left_wrist', 'right_wrist'] if wrist_cameras else ['ego_view']
    video_frames = {}; previews = {}
    for name in camera_names:
        view_stamps = np.array(rows[f'observation.capture.{name}_capture_unix_s']).ravel()
        np.testing.assert_array_equal(view_stamps, stamps)
        video_path = sorted(output_dir.glob(f'videos/**/observation.images.{name}/*.mp4'))[0]
        with av.open(str(video_path)) as video:
            decoded = list(video.decode(video=0))
            assert len(decoded) == frames
            rgb = decoded[0].to_ndarray(format='rgb24')
            assert rgb.shape == (480, 640, 3) and np.std(rgb) > 5
            decoded[0].to_image().save(output_dir / f'preview_{name}.png')
            previews[name] = rgb.astype(float)
            video_frames[name] = len(decoded)
    cameras = json.loads((output_dir / 'meta/cameras.json').read_text())
    assert cameras['ego_view']['mujoco_camera'] == 'robot0_head'
    if wrist_cameras:
        assert cameras['left_wrist']['parent_body'] == 'robot0_left_wrist_yaw_link'
        assert cameras['right_wrist']['parent_body'] == 'robot0_right_wrist_yaw_link'
        assert np.abs(previews['left_wrist'] - previews['right_wrist']).mean() > 5
    report = {'status': 'passed', 'frames': frames, 'tactile_valid_fraction': float(valid.mean()),
              'unique_camera_frames': len(set(stamps)), 'decoded_video_frames': video_frames,
              'camera_requested_fps': {name: cameras[name]['requested_fps'] for name in camera_names},
              'camera_distinct_fps': (len(set(stamps)) - 1) / (stamps[-1] - stamps[0]),
              'camera_age_ms_p50_p95_max': np.percentile(
                  (np.array(rows['observation.capture.frame_unix_s']).ravel() - stamps) * 1000,
                  [50, 95, 100]).tolist(),
              'all_camera_timestamps_aligned': True,
              'max_normal_contact_N': float(np.array(rows[PREFIX + 'sim_normal_force_N']).max()),
              'actual_SONIC_state_action_camera_tactile_parquet': True}
    if interruption_report:
        interrupted_rows=pq.read_table(sorted(output_dir.glob('data/**/*.parquet'))[1]).to_pydict()
        assert np.array(interrupted_rows[PREFIX+'valid']).all()
        count=len(interrupted_rows['timestamp'])
        for name in camera_names:
            path=sorted(output_dir.glob(f'videos/**/observation.images.{name}/*.mp4'))[1]
            with av.open(str(path)) as stream:
                assert sum(1 for _ in stream.decode(video=0))==count
        report['interruption']={**interruption_report,'valid_frames_before_rejection':count,
                                'three_videos_decoded':True}
    return report


if __name__ == '__main__':
    main()
