"""Exercise Menu pause/resume with the native writer, without DDS or a headset."""
import argparse
from collections import deque
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

from g1_sonic_data_exporter import ROOT, collector_class, extended_schema, track_collection_status


def main(output_dir):
    output_dir.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(ROOT))
    import gear_sonic.scripts.run_data_exporter as native
    from gear_sonic.utils.teleop.zmq.zmq_planner_sender import pack_pose_message, build_planner_message
    import pyarrow.parquet as pq
    import zmq

    model = native.get_g1_robot_model()
    features, modality = extended_schema(native, model, 2, no_images=True)
    exporter = native.Gr00tDataExporter.create(save_root=output_dir/'dataset', fps=50,
        features=features, modality_config=modality, task='Menu pause regression', script_config={})
    collection_status = track_collection_status(exporter)
    c = collector_class(native)(camera_host='127.0.0.1', camera_port=16955,
        data_exporter=exporter, robot_model=model, frequency=50, sonic_data_zmq_port=16956,
        state_zmq_port=16957, tactile_endpoint='tcp://127.0.0.1:16958',
        tactile_source='mujoco_contact', no_images=True, sensor_capacity=2,
        collection_status=collection_status)
    expected = []
    frame = 0

    def status(state='running', epoch='one', init_done=True):
        c._simulation_status(dict(simulation_epoch=epoch, simulation_state=state,
                                 source_unix_s=time.time(), teleop_required=True,
                                 sonic_init_done=init_done, collection_scene='reference_apartment',
                                 collection_task='H01', collection_appearance_profile='original'))

    def manager_packet(mode=1, **toggles):
        return pack_pose_message({'stream_mode': np.array([mode], dtype='i4'),
            **{key:np.array([value],dtype='i4') for key,value in toggles.items()}}, topic='manager_state')

    def manager(mode=1, **toggles):
        c._handle_manager_state(manager_packet(mode, **toggles))

    def pose(index=None):
        nonlocal frame
        if index is None:
            frame += 1
            index = frame
        c._handle_pose_message(pack_pose_message(dict(
            smpl_joints=np.full((1,24,3),.2,dtype='f4'), smpl_pose=np.full((1,21,3),.1,dtype='f4'),
            body_quat_w=np.array([[1,0,0,0]],dtype='f4'), joint_pos=np.ones((1,29),dtype='f4'),
            frame_index=np.array([index],dtype='i8'), left_hand_joints=np.ones(7,dtype='f4'),
            right_hand_joints=np.ones(7,dtype='f4'))))

    def sensors(mode=1, reference=True):
        now = time.time()
        c.latest_proprio_msg = {k:np.full(n,.1) for k,n in (
            ('body_q',29), ('left_hand_q',7), ('right_hand_q',7),
            ('last_action',29), ('last_left_hand_action',7), ('last_right_hand_action',7))}
        c.state_receive_time = now
        c.state_receive_monotonic = time.monotonic()
        c.packets.clear()
        c.packets.append(dict(version=1, source=c.tactile_source, source_unix_s=now,
            sequence=frame, sim_time_s=frame*.02, force_world_N=[0.]*48,
            normal_force_N=[0.]*16, contact_count=[0]*16))
        manager(mode)
        if reference:
            if mode in (1,4):
                pose()
            else:
                c._handle_planner_message(build_planner_message(2,[.3,0,0],[1,0,0],speed=.4))

    def toggle():
        c._manager_toggle_dc = True
        c._check_recording_commands()

    def record(mode=1, count=2):
        for _ in range(count):
            sensors(mode)
            if c._episode_state.get_state() == c._episode_state.IDLE:
                toggle()
            before = exporter.episode_buffer['size']
            assert c._add_data_frame()
            assert exporter.episode_buffer['size'] == before+1

    def save(count, mode=1):
        index = c.current_episode_index
        toggle()
        assert c._episode_state.get_state() == c._episode_state.NEED_TO_SAVE
        assert collection_status.record['recording_state'] == 'saving'
        assert c._add_data_frame()
        assert collection_status.record['episode_index'] == index
        assert collection_status.record['decision'] == 'saved'
        expected.append((count, False, mode))

    try:
        status(init_done=False)
        assert collection_status.record['sonic_init_done'] is False
        status()
        assert collection_status.record['sonic_init_done'] is True
        assert collection_status.record['scene'] == 'reference_apartment'
        assert collection_status.record['task'] == 'H01'
        for mode in (1,2,3,5):
            record(mode)
            assert collection_status.record['recording_state'] == 'recording'
            old_frame = frame
            c._initial_yaw = .73
            c.obs_act_buffer.append('old snapshot')
            status('pose_paused')
            assert collection_status.record['collection_paused'] is True
            assert c._initial_yaw == .73
            assert not c.obs_act_buffer and not c.packets
            assert c.latest_proprio_msg is c.latest_image_msg is c.latest_sonic_msg is c.latest_planner_msg is None
            assert not c.capture_camera_client.active
            # The deliberate pause can last longer than the tracking timeout.
            with patch('g1_sonic_data_exporter.time.monotonic', return_value=time.monotonic()+10):
                for _ in range(5):
                    status('pose_paused')
                    assert not c._add_data_frame()
            assert exporter.episode_buffer['size'] == 2
            assert c._episode_state.get_state() == c._episode_state.RECORDING
            assert exporter.meta.total_episodes == len(expected)
            assert not c.latency_annotations.events
            # Any state/action received while paused must be thrown away.
            sensors(4)
            status()
            assert c._initial_yaw == .73 and c._resume_reference_pending
            assert c.latest_proprio_msg is c.latest_image_msg is c.latest_sonic_msg is c.latest_planner_msg is None
            assert not c._add_data_frame()
            sensors(mode, reference=False)
            assert not c._add_data_frame(), 'Native zero fallback used before fresh reference'
            if mode == 1:
                pose(old_frame)
                assert c.latest_sonic_msg is None
                assert not c._add_data_frame(), 'Pre-pause frame admitted on resume'
            sensors(mode)
            reference = c.latest_sonic_msg if mode == 1 else c.latest_planner_msg
            reference['receive_timestamp'] -= 1.
            assert not c._add_data_frame(), 'Stale reference admitted on resume'
            sensors(mode)
            assert c._add_data_frame()
            assert not c._resume_reference_pending
            assert collection_status.record['collection_paused'] is False
            assert exporter.episode_buffer['size'] == 3
            save(3, mode)

        # Timestamp gates apply even after caches are replaced by late packets.
        record()
        status('pose_paused')
        status()
        sensors()
        c.no_images = False
        c.camera_names = ['ego_view']
        c.latest_image_msg = dict(images={'ego_view':np.zeros((2,2,3),dtype='u1')},
                                  timestamps={'ego_view':c.simulation_running_since-.001})
        assert not c._add_data_frame(), 'Pre-pause camera image admitted on resume'
        c.latest_image_msg['timestamps']['ego_view'] = time.time()
        c.state_receive_time = c.simulation_running_since-.001
        assert not c._add_data_frame(), 'Pre-pause state admitted on resume'
        c.state_receive_time = time.time()
        with patch.object(native.GrootDataCollector, '_add_data_frame', return_value=True) as append:
            assert c._add_data_frame()
            append.assert_called_once()
        c.no_images = True
        c.camera_names = []
        assert c._add_data_frame()
        save(3)

        # A save requested before or during pause remains a successful save.
        record()
        toggle()
        status('pose_paused')
        assert c._add_data_frame()
        expected.append((2,False,1))
        assert c._episode_state.get_state() == c._episode_state.IDLE
        toggle()  # Do not create a new episode while paused.
        assert c._episode_state.get_state() == c._episode_state.IDLE
        status()
        record()
        status('pose_paused')
        save(2)
        status()

        # A one-shot Grip+A / Grip+B can arrive at either transition or in
        # the resume queue. Later ordinary heartbeats must not erase it.
        class QueuedSocket:
            def __init__(self, packets):
                self.packets = deque(packets)

            def recv(self, flags):
                if self.packets:
                    return self.packets.popleft()
                raise zmq.Again()

        for transition in ('enter_pause_latched','resume_latched','resume_queued'):
            for abort in (False,True):
                record()
                event = {'toggle_data_abort' if abort else 'toggle_data_collection':1}
                if transition == 'enter_pause_latched':
                    manager(**event)
                    status('pose_paused')
                else:
                    status('pose_paused')
                    if transition == 'resume_latched':
                        manager(4, **event)
                        status()
                    else:
                        queued = QueuedSocket([b'pose old snapshot', b'planner old snapshot',
                            manager_packet(4, **event), manager_packet(1)])
                        with patch.object(c, '_sonic_zmq_socket', queued):
                            status()
                        assert not queued.packets
                        assert c.current_stream_mode == 0 and c.manager_receive_monotonic == 0.
                        assert c.latest_sonic_msg is c.latest_planner_msg is None
                manager(4 if transition=='enter_pause_latched' else 1)
                assert c._manager_toggle_da if abort else c._manager_toggle_dc
                c._check_recording_commands()
                if not abort:
                    assert c._episode_state.get_state() == c._episode_state.NEED_TO_SAVE
                    assert c._add_data_frame()
                assert c._episode_state.get_state() == c._episode_state.IDLE
                expected.append((2,abort,1))
                status()

        for state in ('resetting','stopped','failed','tracking_wait'):
            record()
            status('pose_paused')
            status(state)
            assert c._episode_state.get_state() == c._episode_state.IDLE
            assert not c._add_data_frame()
            expected.append((2,True,1))
            status()

        record()
        status('pose_paused', epoch='new-scene')
        assert c._episode_state.get_state() == c._episode_state.IDLE
        expected.append((2,True,1))
        status(epoch='new-scene')
        record()
        status('pose_paused', epoch='new-scene')
        c._manager_toggle_da = True
        c._check_recording_commands()
        assert c._episode_state.get_state() == c._episode_state.IDLE
        expected.append((2,True,1))
        status(epoch='new-scene')

        # Real-hardware status packets and native mode-4 semantics are unchanged.
        c.tactile_source = 'dex3_dds'
        previous = (c.simulation_state,c.simulation_epoch,c._resume_reference_pending)
        status('pose_paused', epoch='ignored-real')
        assert (c.simulation_state,c.simulation_epoch,c._resume_reference_pending) == previous
        c.tactile_source = 'mujoco_contact'
    finally:
        try:
            c.save_and_cleanup()
        finally:
            collection_status.close()

    assert exporter.meta.info['discarded_episode_indices'] == [i for i,(_,bad,_) in enumerate(expected) if bad]
    for i,(count,bad,mode) in enumerate(expected):
        rows = pq.read_table(exporter.root/f'data/chunk-000/episode_{i:06d}.parquet').to_pydict()
        assert len(rows['timestamp']) == count
        assert np.all(np.array(rows['teleop.stream_mode']) == mode)
        np.testing.assert_allclose(rows['timestamp'], np.arange(count)/50)
        if mode == 1:
            assert np.all(np.asarray(rows['teleop.smpl_joints']) > .19)
        else:
            np.testing.assert_allclose(np.asarray(rows['teleop.planner_movement'])[:,0], .3)
        annotation = json.loads((exporter.root/f'latency_annotations/episode_{i:06d}.json').read_text())
        assert annotation['discarded'] == bad and annotation['frame_count'] == count
        assert not annotation['events'], 'Manual pause mislabelled as a stream failure'
    sessions = [json.loads(line) for line in (exporter.root/'meta/simulation_sessions.jsonl').read_text().splitlines()]
    assert any(e['state']=='pose_paused' and e['recording_preserved'] for e in sessions)
    from g1_collection_status import collection_overview
    overview = collection_overview(output_dir)
    assert sum(row['saved'] for row in overview['groups']) == sum(not bad for _,bad,_ in expected)
    assert sum(row['discarded'] for row in overview['groups']) == sum(bad for _,bad,_ in expected)
    assert overview['current']['active'] is False
    report = dict(status='passed', episodes=len(expected), pause_holds_episode=True,
                  resume_same_episode=True, fresh_reference_and_sensor_gates=True,
                  pose_and_planner_modes=[1,2,3,5], pending_and_paused_save_preserved=True,
                  latched_and_queued_manager_events_preserved=True,
                  reset_stop_and_abort_preserved=True, real_status_behavior_unchanged=True,
                  native_parquet_writer_verified=True, collection_status_pipeline_verified=True,
                  no_hardware_started=True)
    (output_dir/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    main(parser.parse_args().output_dir)
