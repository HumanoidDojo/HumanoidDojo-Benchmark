"""Save/discard three-camera clips after benchmark success/failure, no hardware."""
import argparse
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

from g1_benchmark_results import atomic_json
from g1_sonic_data_exporter import ROOT, collector_class, extended_schema


def main(output):
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(ROOT))
    import av
    import zmq
    import pyarrow.parquet as pq
    import gear_sonic.scripts.run_data_exporter as native
    from gear_sonic.utils.teleop.zmq.zmq_planner_sender import pack_pose_message

    model = native.get_g1_robot_model()
    features, modality = extended_schema(native, model, 2, wrist_cameras=True)
    exporter = native.Gr00tDataExporter.create(save_root=output/'dataset', fps=50,
        features=features, modality_config=modality, task='Terminal capture regression', script_config={})
    c = collector_class(native)(camera_host='127.0.0.1', camera_port=17155,
        data_exporter=exporter, robot_model=model, frequency=50, sonic_data_zmq_port=17156,
        state_zmq_port=17157, tactile_endpoint='tcp://127.0.0.1:17158',
        tactile_source='mujoco_contact', sensor_capacity=2)
    frame = 0
    benchmark = {}
    expected = []

    def status(state='running', **changes):
        benchmark.update(changes)
        c._simulation_status(dict(simulation_epoch=benchmark['attempt_id'], simulation_state=state,
            source_unix_s=time.time(), teleop_required=True, benchmark=dict(benchmark)))

    def manager(**buttons):
        c._handle_manager_state(pack_pose_message(dict(stream_mode=np.array([1],dtype='i4'),
            **{k:np.array([v],dtype=bool) for k,v in buttons.items()}), topic='manager_state'))

    def record():
        nonlocal frame
        frame += 1
        now = time.time()
        c.latest_proprio_msg = {k:np.full(n,.1) for k,n in (
            ('body_q',29),('left_hand_q',7),('right_hand_q',7),
            ('last_action',29),('last_left_hand_action',7),('last_right_hand_action',7))}
        c.state_receive_time = now; c.state_receive_monotonic = time.monotonic()
        c.packets.clear()
        c.packets.append(dict(version=1,source='mujoco_contact',source_unix_s=now,sequence=frame,
            sim_time_s=frame*.02,force_world_N=[0.]*48,normal_force_N=[0.]*16,contact_count=[0]*16))
        images = {}
        for i,(key,spec) in enumerate((k,s) for k,s in features.items() if s['dtype']=='video'):
            images[key.rsplit('.',1)[-1]] = np.full(spec['shape'],40+frame%80+i*40,dtype='u1')
        c.latest_image_msg = dict(images=images,timestamps={k:now for k in images})
        # This fixture injects decoded images without calling the camera reader.
        # Mirror its receive timestamp, otherwise a slow video writer makes the
        # synthetic stream appear stale despite a new image on every frame.
        c.capture_camera_client.latest = c.latest_image_msg
        c.capture_camera_client.last_new = time.monotonic()
        manager()
        c._handle_pose_message(pack_pose_message(dict(
            smpl_joints=np.full((1,24,3),.2,dtype='f4'),smpl_pose=np.full((1,21,3),.1,dtype='f4'),
            body_quat_w=np.array([[1,0,0,0]],dtype='f4'),joint_pos=np.ones((1,29),dtype='f4'),
            frame_index=np.array([frame],dtype='i8'),left_hand_joints=np.ones(7,dtype='f4'),
            right_hand_joints=np.ones(7,dtype='f4'))))
        if c._episode_state.get_state()==c._episode_state.IDLE:
            manager(toggle_data_collection=True); c._check_recording_commands()
        assert c._add_data_frame()

    def decision(discard=False):
        manager(**{'toggle_data_abort' if discard else 'toggle_data_collection':True})
        manager()  # Ordinary heartbeats must not erase a one-shot button edge.
        c._check_recording_commands()
        c._add_data_frame()

    def event_frames(events):
        return [(e['stream'], e['reason'], e['start_frame_index'],
                 e['end_frame_index_exclusive'], e['recorded_frame_count'],
                 e['skipped_sample_count']) for e in events]

    try:
        for outcome in ('SUCCEEDED','FAILED','ABORTED_SYSTEM'):
            for action in ('save','discard','latched_save','pending_save','reset','reset_latched_discard',
                           'reset_queued_discard','reset_latched_save','reset_queued_save','epoch_reset','epoch_queued_save'):
                index = len(expected)
                benchmark.clear()
                benchmark.update(run_id='terminal-video-test',attempt_id=f'{index+1:06d}',
                    status='RUNNING',elapsed_sim_s=10.)
                status()
                for _ in range(8): record()
                # Encoding can exceed a stream-age threshold on a busy host.
                # Terminal hold must leave those earlier observations unchanged
                # and must not add an event for the deliberate pause itself.
                before_hold_events = event_frames(c.latency_annotations.events)
                if action in ('latched_save','pending_save'):
                    manager(toggle_data_collection=True)
                    if action=='pending_save': c._check_recording_commands()
                status('benchmark_finished',status=outcome,reason='fixture')
                assert exporter.meta.total_episodes==index, 'Terminal message saved/discarded without a decision'
                assert exporter.episode_buffer['size']==8
                assert not c.capture_camera_client.active
                for _ in range(3):
                    status('benchmark_finished')
                    c._add_data_frame()
                    if action=='pending_save': break  # Explicit save may finish immediately.
                    assert exporter.episode_buffer['size']==8, 'Frozen frames appended to video'
                if action=='latched_save':
                    c._check_recording_commands(); c._add_data_frame()
                elif action in ('reset', 'reset_latched_discard', 'reset_queued_discard',
                                'reset_latched_save', 'reset_queued_save', 'epoch_reset','epoch_queued_save'):
                    if action in ('reset_latched_discard', 'reset_latched_save'):
                        manager(**{'toggle_data_abort' if action.endswith('discard') else 'toggle_data_collection':True})
                    if action in ('reset_queued_discard', 'reset_queued_save','epoch_queued_save'):
                        class QueuedSocket:
                            def __init__(self):
                                button = 'toggle_data_abort' if action.endswith('discard') else 'toggle_data_collection'
                                self.packet = pack_pose_message(dict(stream_mode=np.array([1],dtype='i4'),
                                    **{button:np.array([True],dtype=bool)}),topic='manager_state')
                            def recv(self, flags):
                                if self.packet is None:raise zmq.Again()
                                packet, self.packet = self.packet, None
                                return packet
                        with patch.object(c, '_sonic_zmq_socket', QueuedSocket()):
                            if action=='epoch_queued_save':
                                status('waiting', attempt_id='new-'+benchmark['attempt_id'])
                            else:
                                status('resetting')
                    elif action=='epoch_reset':
                        status('waiting', attempt_id='new-'+benchmark['attempt_id'])
                    else:
                        status('resetting')
                    # Duplicate state packets cannot save the episode again.
                    status('waiting' if action in ('epoch_reset','epoch_queued_save') else 'resetting')
                elif action!='pending_save':
                    # No fresh robot state, image, tactile or pose is needed
                    # to save already captured data, even long after freeze.
                    assert c.latest_proprio_msg is c.latest_image_msg is None
                    with patch('g1_sonic_data_exporter.time.monotonic',return_value=time.monotonic()+20):
                        decision(action=='discard')
                assert c._episode_state.get_state()==c._episode_state.IDLE
                assert exporter.meta.total_episodes==index+1
                discarded = action in ('discard','reset','reset_latched_discard','reset_queued_discard','epoch_reset')
                link = json.loads((exporter.root/f'meta/benchmark_episodes/episode_{index:06d}.json').read_text())
                assert link['discarded']==discarded and link['frame_count']==8
                assert link['benchmark_result']['status']==outcome
                assert not link['accepted_expert']
                annotation=json.loads((exporter.root/f'latency_annotations/episode_{index:06d}.json').read_text())
                assert event_frames(annotation['events']) == before_hold_events, \
                    'Intentional terminal freeze changed stream-loss observations'
                if action!='reset':
                    status('benchmark_finished')
                    decision()  # After save/discard, cannot start a new terminal episode.
                    assert c._episode_state.get_state()==c._episode_state.IDLE
                    assert exporter.episode_buffer['size']==0
                expected.append(dict(outcome=outcome,action=action,discarded=discarded))
    finally:
        c.save_and_cleanup()

    decoded = 0
    for index, item in enumerate(expected):
        rows=pq.read_table(exporter.root/f'data/chunk-000/episode_{index:06d}.parquet')
        assert rows.num_rows==8
        np.testing.assert_allclose(rows['timestamp'].to_numpy(),np.arange(8)/50)
        for key in exporter.meta.video_keys:
            path=exporter.root/exporter.meta.get_video_file_path(index,key)
            with av.open(str(path)) as video:
                frames=list(video.decode(video=0))
            assert len(frames)==8,(path,len(frames))
            decoded += 1
    assert exporter.meta.info['discarded_episode_indices']==[i for i,x in enumerate(expected) if x['discarded']]
    report=dict(status='passed',episodes=len(expected),decoded_videos=decoded,frames_per_video=8,
        outcomes=['SUCCEEDED','FAILED','ABORTED_SYSTEM'],native_video_and_parquet_writer=True,
        terminal_buffer_preserved=True,save_and_discard_buttons_work=True,
        latched_and_pending_save_preserved=True,no_frozen_frames_appended=True,
        no_stale_stream_annotation_during_terminal_hold=True,no_new_episode_after_terminal_save=True,
        reset_without_decision_discards=True,queued_discard_beats_reset_default=True,
        queued_save_beats_reset_default=True,epoch_change_auto_discards=True,
        no_hardware_started=True,cases=expected)
    atomic_json(output/'report.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    main(parser.parse_args().output_dir.resolve())
