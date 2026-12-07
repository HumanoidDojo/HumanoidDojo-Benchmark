"""Verify stream delays keep an episode open, using the native writer and Parquet.

Uses synthetic sensor packets, no robot or headset. Run in SONIC's data Python.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from g1_capture_quality import TimingThresholdMonitor
from g1_sonic_data_exporter import ROOT, collector_class, extended_schema
from g1_tactile import PREFIX


def monitor_checks():
    clock = [0.]
    messages = []
    m = TimingThresholdMonitor(clock=lambda: clock[0], emit=messages.append)
    for i in range(20):
        clock[0] = i * .02
        m.log_time_delta(1.026 + i * .02)
    assert m.failure_count == 20 and len(messages) == 1
    m.log_time_delta(.001)
    assert len(messages) == 1, 'A healthy sample printed a stale warning'
    clock[0] = 6.
    m.log_time_delta(.001)
    assert m.failure_count == 0 and not m.is_threshold_exceeded()
    for _ in range(3):m.log_time_delta(.12)
    assert m.failure_count == 3 and len(messages) == 2
    m.reset()
    assert m.failure_count == 0
    return dict(rolling_window=True, healthy_sample_quiet=True, warnings_rate_limited=True)


def main(args):
    args.output_dir.mkdir(parents=True, exist_ok=False)
    report = dict(status='failed', timing_monitor=monitor_checks())
    sys.path.insert(0, str(ROOT))
    import gear_sonic.scripts.run_data_exporter as native
    from gear_sonic.utils.teleop.zmq.zmq_planner_sender import pack_pose_message, build_planner_message
    import pyarrow.parquet as pq
    model = native.get_g1_robot_model()
    features, modality = extended_schema(native, model, 2, no_images=True)
    exporter = native.Gr00tDataExporter.create(save_root=args.output_dir/'dataset', fps=50,
        features=features, modality_config=modality, task='capture freshness regression', script_config={})
    c = collector_class(native)(camera_host='127.0.0.1', camera_port=15955,
        data_exporter=exporter, robot_model=model, frequency=50, sonic_data_zmq_port=15956,
        state_zmq_port=15957, tactile_endpoint='tcp://127.0.0.1:15958',
        tactile_source='mujoco_contact', no_images=True, sensor_capacity=2, pose_trace=args.pose_trace)
    frame = 0
    expected = []
    def status(epoch='one', state='running', teleop=True):
        c._simulation_status(dict(simulation_epoch=epoch, simulation_state=state,
                                 source_unix_s=time.time(), teleop_required=teleop))
    def refresh(mode=1, same_frame=False):
        nonlocal frame
        now = time.time()
        c.latest_proprio_msg = {k:np.full(n, .1) for k,n in (
            ('body_q',29),('left_hand_q',7),('right_hand_q',7),
            ('last_action',29),('last_left_hand_action',7),('last_right_hand_action',7))}
        c.state_receive_time=now; c.state_receive_monotonic=time.monotonic()
        c.packets.clear()
        if c.tactile_source == 'mujoco_contact':
            c.packets.append(dict(version=1,source='mujoco_contact',source_unix_s=now-.001,
                sequence=frame,sim_time_s=frame*.02,force_world_N=[0.]*48,
                normal_force_N=[0.]*16,contact_count=[0]*16))
        else:
            for side in ('left','right'):
                c.packets.append(dict(version=1,source='dex3_dds',source_unix_s=now-.001,
                    sequence=frame,side=side,sensors=[dict(pressure=[1.]*12,temperature=[20.]*12,lost=0,reserve=0)]))
        c._handle_manager_state(pack_pose_message({'stream_mode':np.array([mode],dtype='i4')},topic='manager_state'))
        if mode in (1,4):
            if not same_frame:frame+=1
            c._handle_pose_message(pack_pose_message(dict(
                smpl_joints=np.full((1,24,3),.2,dtype='f4'),smpl_pose=np.full((1,21,3),.1,dtype='f4'),
                body_quat_w=np.array([[1,0,0,0]],dtype='f4'),joint_pos=np.ones((1,29),dtype='f4'),
                frame_index=np.array([frame],dtype='i8'),left_hand_joints=np.ones(7,dtype='f4'),
                right_hand_joints=np.ones(7,dtype='f4'))))
        else:
            c._handle_planner_message(build_planner_message(2,[.3,0,0],[1,0,0],speed=.4))
    def begin():
        c._manager_toggle_dc=True;c._check_recording_commands()
        assert c._episode_state.get_state()==c._episode_state.RECORDING
    def record(n=3, mode=1):
        for _ in range(n):
            refresh(mode)
            if c._episode_state.get_state()==c._episode_state.IDLE:begin()
            before=exporter.episode_buffer['size']
            assert c._add_data_frame()
            assert exporter.episode_buffer['size']==before+1
    def save():
        c._manager_toggle_dc=True;c._check_recording_commands()
        assert c._episode_state.get_state()==c._episode_state.NEED_TO_SAVE
        # Preserve a requested save even if streams disappear afterward.
        c.latest_sonic_msg=None;c.packets.clear()
        assert c._add_data_frame()
    try:
        c._poll_sonic_zmq_messages()
        with c.telemetry.timer('trace_regression'):pass
        status()
        cases=('pose_stale','pose_frozen','pose_missing','tactile_stale','tactile_missing',
               'manager_stale','state_stale','state_missing','planner_stale')
        for case in cases:
            mode=2 if case=='planner_stale' else 1
            record(mode=mode)
            refresh(mode)
            if case in ('pose_stale','pose_frozen'):
                c.pose_receive_monotonic-=1.026
                c.latest_sonic_msg['receive_timestamp']-=1.026
                if case=='pose_frozen':
                    old=c.latest_sonic_msg
                    refresh(same_frame=True)
                    assert c.latest_sonic_msg is old
            elif case=='pose_missing':c.latest_sonic_msg=None
            elif case=='tactile_stale':c.packets[0]['source_unix_s']-=1.
            elif case=='tactile_missing':c.packets.clear()
            elif case=='manager_stale':c.manager_receive_monotonic-=1.
            elif case=='state_stale':c.state_receive_monotonic-=1.
            elif case=='state_missing':c.latest_proprio_msg=None
            elif case=='planner_stale':
                c.planner_receive_monotonic-=1.
                c.latest_planner_msg['receive_timestamp']-=1.
            added=c._add_data_frame()
            assert added == (case!='state_missing'),case
            assert exporter.meta.total_episodes==len(expected),case
            assert exporter.episode_buffer['size']==3+int(added),case
            assert c._episode_state.get_state()==c._episode_state.RECORDING,case
            refresh(mode)
            assert c._add_data_frame(),'Fresh data did not continue the same episode'
            save()
            expected.append((4+int(added),False,mode,case))
        # Actual scene stop/failure still closes an unfinished episode.
        for case in ('stopped','failed'):
            record();status(state=case)
            assert not c._add_data_frame()
            assert c._episode_state.get_state()==c._episode_state.IDLE
            assert exporter.meta.total_episodes==len(expected)+1
            c._manager_toggle_dc=True;c._check_recording_commands()
            assert c._episode_state.get_state()==c._episode_state.IDLE
            expected.append((3,True,1,case))
            status(epoch=case+'-reconnected')
        for mode in (1,2,3,5):
            record(mode=mode);save();expected.append((3,False,mode,'healthy'))
        # Two consecutive stale frames form one interval; recovery separates
        # a later timeout into a second event in the same saved episode.
        record(n=2)
        for _ in range(2):
            refresh();c.latest_sonic_msg['receive_timestamp']-=.15
            assert c._add_data_frame()
        refresh();assert c._add_data_frame()
        refresh();c.latest_sonic_msg['receive_timestamp']-=.2
        assert c._add_data_frame()
        refresh();assert c._add_data_frame()
        save();expected.append((7,False,1,'two_bursts'))
        # Real DDS faults are represented by masks and keep the episode open.
        c.tactile_source='dex3_dds'
        for fault in ('missing_hand','nonfinite'):
            record();refresh()
            if fault=='missing_hand':c.packets.pop()
            else:c.packets[0]['sensors'][0]['pressure'][0]=float('nan')
            assert c._add_data_frame()
            assert c._episode_state.get_state()==c._episode_state.RECORDING
            refresh();assert c._add_data_frame()
            save();expected.append((5,False,1,fault))
        record();save();expected.append((3,False,1,'healthy'))
        # Legacy controls can start before teleop/tactile streams arrive.
        c.tactile_source='mujoco_contact';status('keyboard',teleop=False)
        refresh();c.current_stream_mode=0;c.latest_sonic_msg=c.latest_planner_msg=None
        c.packets.clear()
        begin();assert c._add_data_frame();save();expected.append((1,False,0,'keyboard'))
        report.update(fault_cases=list(cases)+['missing_hand','nonfinite'],episodes=len(expected),
                      continued_after_stream_recovery=True,auto_discard_on_stale=False,
                      pending_save_preserved=True,planner_modes_2_3_5_preserved=True)
    finally:
        c.save_and_cleanup()
    assert exporter.meta.info['discarded_episode_indices']==[i for i,(_,bad,_,_) in enumerate(expected) if bad]
    for i,(n,bad,mode,case) in enumerate(expected):
        rows=pq.read_table(exporter.root/f'data/chunk-000/episode_{i:06d}.parquet').to_pydict()
        assert len(rows['timestamp'])==n
        assert np.all(np.array(rows['teleop.stream_mode'])==mode)
        if mode==1:
            pose=np.array(rows['teleop.smpl_joints'])
            assert np.all(pose[:2 if case=='two_bursts' else 3]>.19)
            if case in ('pose_stale','pose_frozen','pose_missing'):
                assert not pose[3].any() and np.all(pose[4]>.19)
        elif mode in (2,3,5):
            planner=np.array(rows['teleop.planner_movement'])
            np.testing.assert_allclose(planner[:3,0],.3)
            if case=='planner_stale':
                assert not planner[3].any()
                np.testing.assert_allclose(planner[4,0],.3)
        if case in ('tactile_stale','tactile_missing'):
            assert rows[PREFIX+'valid'][3]==[0,0]
            assert rows[PREFIX+'valid'][4]==[1,1]
        elif case=='missing_hand':assert rows[PREFIX+'valid'][3]==[1,0]
        elif case=='nonfinite':assert 0 in rows[PREFIX+'sensor_finite'][3]
        annotation=json.loads((exporter.root/f'latency_annotations/episode_{i:06d}.json').read_text())
        assert annotation['episode_index']==i and annotation['frame_count']==n
        assert annotation['discarded']==bad and annotation['video_files']=={}
        assert annotation['event_count']==len(annotation['events'])
        if case=='healthy':assert annotation['events']==[]
        streams={'pose_stale':'pose','pose_frozen':'pose','pose_missing':'pose',
                 'planner_stale':'planner','manager_stale':'manager','state_stale':'robot_state',
                 'state_missing':'robot_state','tactile_stale':'tactile.left','tactile_missing':'tactile.left'}
        if case in streams:
            events=[e for e in annotation['events'] if e['stream']==streams[case]]
            assert len(events)==1,(case,events)
            event=events[0]
            assert event['start_frame_index']==3
            assert event['end_frame_index_exclusive']==(3 if case=='state_missing' else 4)
            assert event['video_start_s']==3/50
            assert event['end_reason']=='cleared_at_next_check'
            assert event['observed_duration_s']>=0
            if case=='state_missing':
                assert event['recorded_frame_count']==0 and event['skipped_sample_count']==1
                assert event['skipped_boundaries'][0]['before_frame_index']==3
                assert event['skipped_boundaries'][0]['before_frame_exists']
            else:
                assert event['recorded_frame_count']==1 and event['skipped_sample_count']==0
        elif case=='two_bursts':
            events=[e for e in annotation['events'] if e['stream']=='pose']
            assert [(e['start_frame_index'],e['end_frame_index_exclusive']) for e in events]==[(2,4),(5,6)]
            assert [e['recorded_frame_count'] for e in events]==[2,1]
            assert not np.array(rows['teleop.smpl_joints'])[2:4].any()
        # The video clock must agree with the actual Parquet timestamp.
        for event in annotation['events']:
            if event['recorded_frame_count']:
                np.testing.assert_allclose(event['video_start_s'],rows['timestamp'][event['start_frame_index']])
    assert len(list((exporter.root/'latency_annotations').glob('*.json')))==len(expected)
    assert not (exporter.root/'meta/capture_quality.jsonl').exists()
    # Exercise the restored default timeout branch without starting a simulation.
    import inspect
    from g1_sonic_demo import SonicProcess,TeleopStopped
    sonic=SonicProcess.__new__(SonicProcess)
    sonic.tracking_loss=inspect.signature(SonicProcess).parameters['tracking_loss'].default
    assert sonic.tracking_loss=='stop'
    sonic.teleop=sonic.started=True
    sonic.input_selected=0;sonic.input_since=time.monotonic()-2
    sonic.teleop_status=np.array([0.,1.1,0.,0.,0.,0.])
    sonic._exchange_once=lambda state:np.zeros(225)
    try:sonic.exchange(np.zeros(1))
    except TeleopStopped as exc:assert 'more than 1 second' in str(exc)
    else:raise AssertionError('Default tracking loss did not stop the simulation')
    report.update(status='passed',native_zero_fallback_verified=True,tactile_masks_verified=True,
                  default_tracking_loss='stop',latency_frame_mapping_verified=True,
                  consecutive_timeouts_grouped=True,separate_bursts_preserved=True)
    (args.output_dir/'report.json').write_text(json.dumps(report,indent=2))
    if args.pose_trace:
        trace=[json.loads(line) for line in (exporter.root/'meta/pose_timing.jsonl').read_text().splitlines()]
        assert {'collector_stage','collector_poll','pose_received'} <= {r['event'] for r in trace}
        assert c.pose_trace.error is None
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--pose-trace',action='store_true')
    main(parser.parse_args())
