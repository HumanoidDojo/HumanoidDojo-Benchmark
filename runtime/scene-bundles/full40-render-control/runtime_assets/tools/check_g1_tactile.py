"""Physics / schema checks; --export also exercises the real SONIC LeRobot writer."""
import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

from g1_tactile import LINKS, PREFIX, SIDES, SimTactile, hand_state_packet, tactile_frame


def physics_checks():
    import mujoco
    measured = []
    for tracked_floor in (False, True):
        palm = 'left_hand_palm_link_collision_0'
        geoms = []
        for side in SIDES:
            for link in LINKS:
                name = f'{side}_hand_{link}_link_collision_0'
                if name != palm:
                    geoms.append(f'<geom name="{name}" type="sphere" size=".01" pos="{len(geoms)+3} 0 3"/>')
        floor_name, sphere_name = (palm, 'object') if tracked_floor else ('floor', palm)
        xml = f'''<mujoco><option timestep=".002"/><worldbody>
          <geom name="{floor_name}" type="plane" size="1 1 .1"/>
          {''.join(geoms)}
          <body pos="0 0 .1"><freejoint/><geom name="{sphere_name}" type="sphere" size=".1" mass="1"/></body>
        </worldbody></mujoco>'''
        model = mujoco.MjModel.from_xml_string(xml); data = mujoco.MjData(model)
        for _ in range(1000):
            mujoco.mj_step(model, data)
        sampler = SimTactile(model, data)
        before = [a.copy() for a in (data.qpos, data.qvel, data.ctrl, data.qacc)]
        packet = sampler.sample()
        for old, current in zip(before, (data.qpos, data.qvel, data.ctrl, data.qacc)):
            np.testing.assert_array_equal(old, current)
        expected = -9.81 if tracked_floor else 9.81
        np.testing.assert_allclose(packet['force_world_N'][:3], [0, 0, expected], atol=.01)
        assert packet['contact_count'][0] > 0
        np.testing.assert_allclose(packet['normal_force_N'][0], 9.81, atol=.01)
        assert not any(packet['contact_count'][1:])
        measured.append(packet['force_world_N'][2])
    return {'force_on_hand_world_z_N': measured, 'sampling_does_not_mutate_physics': True}


def raw_checks():
    sensor = SimpleNamespace(pressure=list(range(12)), temperature=[20.] * 12, lost=2**32-1, reserve=19)
    packet = hand_state_packet('left', SimpleNamespace(press_sensor_state=[sensor]), 8, 100.)
    fresh = tactile_frame([packet], 100.02, 'dex3_dds', capacity=2)
    assert fresh[PREFIX + 'valid'].tolist() == [1, 0]
    assert fresh[PREFIX + 'sensor_count'].tolist() == [1, 0]
    np.testing.assert_array_equal(fresh[PREFIX + 'pressure_raw'][:12], range(12))
    assert fresh[PREFIX + 'lost_raw'][0] == 2**32-1
    bad = {**packet, 'sensors': [{**packet['sensors'][0], 'pressure': [float('nan')] + list(range(1, 12))}]}
    invalid = tactile_frame([bad], 100.02, 'dex3_dds', capacity=2)
    assert invalid[PREFIX + 'sensor_present'][0] == 1
    assert invalid[PREFIX + 'sensor_finite'][0] == 0
    assert np.isfinite(invalid[PREFIX + 'pressure_raw']).all()
    for target in (99.99, 100.2):
        stale = tactile_frame([packet], target, 'dex3_dds', capacity=2)
        assert not stale[PREFIX + 'valid'].any()
        assert not stale[PREFIX + 'sensor_present'].any()
    empty = hand_state_packet('left', SimpleNamespace(press_sensor_state=[]), 9, 100.)
    assert not tactile_frame([empty], 100.02, 'dex3_dds')[PREFIX + 'valid'].any()
    overflow = {**packet, 'sensors': packet['sensors'] * 3}
    try:
        tactile_frame([overflow], 100.02, 'dex3_dds', capacity=2)
    except ValueError:
        pass
    else:
        raise AssertionError('Capacity overflow silently truncated hardware data')
    return {'fresh_stale_future_empty_overflow_masks': 'passed', 'uint32_loss_field_preserved': True}


def export_checks(root, output, wrist_cameras=False, sim_packet=None):
    sys.path.insert(0, str(root))
    import gear_sonic.scripts.run_data_exporter as native
    from g1_sonic_data_exporter import collector_class, extended_schema
    import pyarrow.parquet as pq
    import zmq
    from gear_sonic.utils.teleop.zmq.zmq_planner_sender import pack_pose_message, build_planner_message
    model = native.get_g1_robot_model()
    features, modality = extended_schema(native, model, 2, wrist_cameras=wrist_cameras)
    assert all(features[k] == v for k, v in native.get_features_sonic_vla(model).items())
    for key, original in native.get_modality_config_sonic_vla(model).items():
        assert all(modality[key][k] == v for k, v in original.items())
    exporter = native.Gr00tDataExporter.create(save_root=output, fps=50, features=features,
        modality_config=modality, task='synthetic exporter validation', script_config={'test': True})
    collector = collector_class(native)(camera_host='127.0.0.1', camera_port=15955,
        data_exporter=exporter, robot_model=model, frequency=50,
        sonic_data_zmq_port=15956, state_zmq_port=15957,
        tactile_endpoint='tcp://127.0.0.1:15958',
        tactile_source='mujoco_contact' if sim_packet else 'dex3_dds', sensor_capacity=2)
    if sim_packet:
        collector._simulation_status(dict(simulation_epoch='taxel-schema-check', simulation_state='running',
                                          source_unix_s=time.time()-.01, teleop_required=True))
    # No live robot required: use the same native episode controls and frame builder.
    collector.latest_proprio_msg = {k: np.zeros(n) for k, n in [
        ('body_q', 29), ('left_hand_q', 7), ('right_hand_q', 7),
        ('last_action', 29), ('last_left_hand_action', 7), ('last_right_hand_action', 7)]}
    sensor = SimpleNamespace(pressure=list(range(12)), temperature=[20.] * 12, lost=3, reserve=4)
    expected_frames=[];expected_discarded=[]
    def frames(count, planner_stale_indices=()):
        for i in range(count):
            now = time.time()
            collector.state_receive_time = now; collector.state_receive_monotonic = time.monotonic()
            collector.latest_image_msg = {
                'timestamps': {name: now for name in collector.camera_names},
                'images': {name: np.full((480, 640, 3), (i + 40 * index) % 255, dtype=np.uint8)
                           for index, name in enumerate(collector.camera_names)}}
            if sim_packet:
                collector.packets.append({**sim_packet, 'source_unix_s': now-.001, 'sequence':i})
            else:
                for side in SIDES:
                    collector.packets.append(hand_state_packet(side, SimpleNamespace(press_sensor_state=[sensor]), i, now - .001))
            collector._handle_manager_state(pack_pose_message({'stream_mode':np.array([2],dtype='i4')},topic='manager_state'))
            collector._handle_planner_message(build_planner_message(0,[0,0,0],[1,0,0]))
            if i in planner_stale_indices:
                collector.latest_planner_msg['receive_timestamp'] -= 1.
            if collector._episode_state.get_state()==collector._episode_state.IDLE:
                collector._manager_toggle_dc = True;collector._check_recording_commands()
            assert collector._add_data_frame()
    try:
        frames(8, planner_stale_indices=(2,3))
        if wrist_cameras:
            # A fresh head frame must not hide a missing or stale wrist frame.
            for missing in (True, False):
                bad = dict(collector.latest_image_msg['timestamps'])
                if missing:
                    bad.pop('left_wrist')
                else:
                    bad['left_wrist'] -= 1.
                original = collector.latest_image_msg['timestamps']
                collector.latest_image_msg['timestamps'] = bad
                assert not collector._add_data_frame()
                assert not collector._add_data_frame()  # Same gap must not create duplicate events.
                assert exporter.episode_buffer['size'] == 8
                assert exporter.meta.total_episodes == len(expected_frames)
                assert collector._episode_state.get_state() == collector._episode_state.RECORDING
                collector.latest_image_msg['timestamps'] = original
                frames(1)
                assert exporter.episode_buffer['size'] == 9
                # Save the same episode after the camera has recovered.
                collector._manager_toggle_dc = True; collector._check_recording_commands()
                assert collector._add_data_frame()
                expected_frames.append(9)
                frames(8)
        collector._manager_toggle_dc = True; collector._check_recording_commands()
        collector.latest_image_msg = None  # Save must work even when camera has disappeared.
        collector._add_data_frame()
        expected_frames.append(8)
        frames(3)
        collector._manager_toggle_da = True; collector._check_recording_commands()
        expected_discarded.append(len(expected_frames));expected_frames.append(3)
        assert exporter.meta.info['discarded_episode_indices'] == expected_discarded
        frames(2)  # Cleanup must mark this unfinished episode discarded.
        if wrist_cameras:
            collector.latest_image_msg['timestamps']['right_wrist'] -= 1.
            assert not collector._add_data_frame()  # Tail gap has no next recorded frame.
        expected_discarded.append(len(expected_frames));expected_frames.append(2)
    finally:
        collector.save_and_cleanup()
        collector._image_subscriber.close(); collector._keyboard_listener.close()
    files = sorted(output.glob('data/**/*.parquet'))
    assert len(files) == len(expected_frames)
    rows = pq.read_table(files[0]).to_pydict()
    assert len(rows['observation.state']) == expected_frames[0]
    assert rows[PREFIX + 'valid'][0] == [1, 1]
    if sim_packet:
        np.testing.assert_allclose(rows[PREFIX+'sim_taxel_normal_force_N'][0],sim_packet['taxel_normal_force_N'],rtol=1e-6)
        assert rows[PREFIX+'sim_taxel_valid'][0] == sim_packet['taxel_valid']
        assert not any(rows[PREFIX+'pressure_raw'][0])
    else:
        assert rows[PREFIX + 'pressure_raw'][0][:12] == list(range(12))
    assert len(rows['action.wbc'][0]) == 43
    info = json.loads((output / 'meta/info.json').read_text())
    assert info['discarded_episode_indices'] == expected_discarded
    videos = list(output.glob('videos/**/*.mp4'))
    assert len(videos) == len(expected_frames) * len(collector.camera_names)
    import av
    for index, count in enumerate(expected_frames):
        table = pq.read_table(files[index])
        assert table.num_rows == count
        annotation=json.loads((output/f'latency_annotations/episode_{index:06d}.json').read_text())
        assert annotation['frame_count']==count and annotation['discarded']==(index in expected_discarded)
        assert set(annotation['video_files'])==set(collector.camera_names)
        for name in collector.camera_names:
            path = output / f'videos/chunk-000/observation.images.{name}/episode_{index:06d}.mp4'
            assert output/annotation['video_files'][name]==path
            with av.open(str(path)) as video:
                decoded=list(video.decode(video=0))
                assert len(decoded) == count
                if index==0:
                    event=next(e for e in annotation['events'] if e['stream']=='planner')
                    assert event['start_frame_index']==2 and event['end_frame_index_exclusive']==4
                    assert event['recorded_frame_count']==2
                    np.testing.assert_allclose(float(decoded[2].pts*decoded[2].time_base),event['video_start_s'])
                    np.testing.assert_allclose(float(decoded[4].pts*decoded[4].time_base),event['video_end_s'])
                if wrist_cameras and index in (0,1):
                    events=[e for e in annotation['events'] if e['stream']=='camera.left_wrist']
                    assert len(events)==1 and events[0]['skipped_sample_count']==2
                    event=events[0]
                    assert event['recorded_frame_count']==0 and event['start_frame_index']==8
                    boundary=event['skipped_boundaries'][0]
                    assert boundary['after_frame_index']==7 and boundary['before_frame_index']==8
                    assert boundary['before_frame_exists']
                    np.testing.assert_allclose(float(decoded[8].pts*decoded[8].time_base),boundary['video_time_s'])
        if wrist_cameras and index==len(expected_frames)-1:
            event=next(e for e in annotation['events'] if e['stream']=='camera.right_wrist')
            assert event['end_reason']=='episode_end'
            assert not event['skipped_boundaries'][0]['before_frame_exists']
            assert event['video_start_s']==count/50
    return {'native_fields_preserved': True, 'episode_frames': expected_frames,
            'discarded_episode_indices': expected_discarded, 'video_count': len(videos),
            'camera_names': collector.camera_names, 'parquet_and_video_roundtrip': 'passed',
            'latency_json_matches_video_pts':True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', action='store_true')
    parser.add_argument('--wrist-cameras', action='store_true')
    parser.add_argument('--sim-packet', type=Path, help='Exercise export with a saved MuJoCo tactile packet')
    parser.add_argument('--sonic-root', type=Path, default=Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl'))
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    report = raw_checks()
    if args.export:
        if args.output_dir is None or args.output_dir.exists():
            parser.error('--export requires a new --output-dir')
        packet = json.loads(args.sim_packet.read_text()) if args.sim_packet else None
        report.update(export_checks(args.sonic_root, args.output_dir, args.wrist_cameras, packet))
    else:
        report.update(physics_checks())
    print(json.dumps(report, indent=2))
    if args.export:
        (args.output_dir/'report.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
