"""Scene resets + real SONIC/DDS + persistent three-camera LeRobot collector.

Run in RoboCasa's Python on the desktop. Synthetic PICO packets replace headset
input; R is injected through the actual GLFW key callback, active and waiting.
SONIC-native limits do not trigger scene resets; this checks the R lifecycle.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl')


def lifecycle(args):
    """Missed reset notifications and already-requested saves, with real Parquet."""
    args.output_dir.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(ROOT))
    import gear_sonic.scripts.run_data_exporter as native
    from g1_sonic_data_exporter import collector_class,extended_schema
    model=native.get_g1_robot_model()
    features,modality=extended_schema(native,model,2,no_images=True)
    exporter=native.Gr00tDataExporter.create(save_root=args.output_dir/'dataset',fps=50,
        features=features,modality_config=modality,task='synthetic reset boundaries',script_config={})
    c=collector_class(native)(camera_host='127.0.0.1',camera_port=15955,
        data_exporter=exporter,robot_model=model,frequency=50,sonic_data_zmq_port=15956,
        state_zmq_port=15957,tactile_endpoint='tcp://127.0.0.1:15958',tactile_source='mujoco_contact',
        no_images=True,sensor_capacity=2)
    def status(epoch,state):
        c._simulation_status(dict(simulation_epoch=epoch,simulation_state=state,source_unix_s=time.time(),
                                  teleop_required=False))
    def fresh(value=0.):
        c.latest_proprio_msg={k:np.full(size,value,dtype=float) for k,size in (
            ('body_q',29),('left_hand_q',7),('right_hand_q',7),
            ('last_action',29),('last_left_hand_action',7),('last_right_hand_action',7))}
        c.state_receive_time=time.time();c.state_receive_monotonic=time.monotonic()
        c.packets.append(dict(version=1,source='mujoco_contact',source_unix_s=c.state_receive_time-.001,
            sequence=1,sim_time_s=.02,force_world_N=[0.]*48,normal_force_N=[0.]*16,contact_count=[0]*16))
    def begin():
        fresh()
        c._manager_toggle_dc=True;c._check_recording_commands()
    def frames(n,value):
        for _ in range(n):
            fresh(value)
            assert c._add_data_frame()
    try:
        status('first','running');begin();frames(3,1)
        # Lose the old resetting message: a new epoch alone must close the old episode.
        status('second','running')
        assert exporter.meta.info['discarded_episode_indices']==[0]
        assert exporter.meta.total_episodes==1 and c.latest_proprio_msg is None
        status('second','running')
        assert exporter.meta.total_episodes==1
        begin();frames(2,2)
        c._manager_toggle_dc=True;c._check_recording_commands()
        assert c._episode_state.get_state()==c._episode_state.NEED_TO_SAVE
        status('second','resetting')
        assert exporter.meta.total_episodes==2
        assert exporter.meta.info['discarded_episode_indices']==[0]
        begin()
        assert c._episode_state.get_state()==c._episode_state.IDLE
        status('third','waiting');begin()
        assert c._episode_state.get_state()==c._episode_state.IDLE
        status('third','running');begin()
        c.latest_proprio_msg={'body_q':np.zeros(29)}
        c.state_receive_time=c.simulation_running_since-.001
        c.state_receive_monotonic=time.monotonic()
        assert not c._add_data_frame(),'A pre-reset state was accepted'
        frames(2,3)
        c.tactile_source='dex3_dds';status('ignored-real','waiting')
        assert c.simulation_epoch=='third' and c.simulation_state=='running'
    finally:
        c.save_and_cleanup()
    import pyarrow.parquet as pq
    for i,(n,value) in enumerate(((3,1),(2,2),(2,3))):
        rows=pq.read_table(exporter.root/f'data/chunk-000/episode_{i:06d}.parquet').to_pydict()
        assert len(rows['timestamp'])==n
        np.testing.assert_array_equal(np.array(rows['observation.state']),np.full((n,43),value))
    assert exporter.meta.info['discarded_episode_indices']==[0,2]
    events=[json.loads(line) for line in (exporter.root/'meta/simulation_sessions.jsonl').read_text().splitlines()]
    reset_event=next(event for event in events if event['epoch']=='second' and event['state']=='running')
    assert reset_event['auto_discarded'] and reset_event['discarded'] and not reset_event['auto_saved']
    save_event=next(event for event in events if event['epoch']=='second' and event['state']=='resetting')
    assert not save_event['auto_discarded'] and not save_event['discarded']
    report=dict(status='passed',missed_reset_event_handled=True,duplicate_events_idempotent=True,
                pending_save_preserved=True,stale_state_rejected=True,real_source_unchanged=True,
                frames=[3,2,2],discarded=[0,2],reset_auto_discard=True)
    (args.output_dir/'report.json').write_text(json.dumps(report,indent=2))


def collect(args):
    sys.path.insert(0,str(ROOT))
    import gear_sonic.scripts.run_data_exporter as native
    from g1_sonic_data_exporter import collector_class,extended_schema
    model=native.get_g1_robot_model()
    config=native.poll_robot_config_zmq('127.0.0.1',15557,90)
    features,modality=extended_schema(native,model,16,wrist_cameras=True)
    destination=args.output_dir/'dataset'
    exporter=native.Gr00tDataExporter.create(save_root=destination,fps=50,features=features,
        modality_config=modality,task='synthetic reset regression',script_config=config)
    collector=collector_class(native)(camera_host='127.0.0.1',camera_port=15555,
        data_exporter=exporter,robot_model=model,frequency=50,sonic_data_zmq_port=15556,
        state_zmq_port=15557,tactile_endpoint='tcp://127.0.0.1:15558',tactile_source='mujoco_contact')
    first_epoch=None;last_epoch=None;frames_by_epoch={};done=False
    deadline=time.monotonic()+180
    try:
        while time.monotonic()<deadline:
            before=time.monotonic()
            collector._poll_state_zmq();collector._poll_sonic_zmq_messages()
            msg=collector._image_subscriber.read()
            if msg is not None:collector.latest_image_msg=msg
            epoch=collector.simulation_epoch
            if collector.simulation_state=='running':
                if first_epoch is None:first_epoch=epoch
                if collector._episode_state.get_state()==collector._episode_state.IDLE:
                    if epoch!=first_epoch:
                        assert exporter.meta.info['discarded_episode_indices']==[0]
                        assert exporter.meta.total_episodes==1
                    collector._manager_toggle_dc=True;collector._check_recording_commands()
                old_size=exporter.episode_buffer['size']
                collector._add_data_frame()
                if exporter.episode_buffer['size']>old_size:
                    frames_by_epoch[epoch]=frames_by_epoch.get(epoch,0)+1
                if epoch==first_epoch and exporter.episode_buffer['size']>=40:
                    (args.output_dir/'ready_to_reset').touch()
                elif epoch!=first_epoch and exporter.episode_buffer['size']>=40:
                    last_epoch=epoch
                    collector._manager_toggle_dc=True;collector._check_recording_commands()
                    collector._add_data_frame();done=True;break
            elif collector.simulation_state is not None:
                # Reset must block recording commands while waiting for control.
                collector._manager_toggle_dc=True;collector._check_recording_commands()
                assert collector._episode_state.get_state()==collector._episode_state.IDLE
                if collector.simulation_state=='waiting' and first_epoch is not None and epoch!=first_epoch:
                    (args.output_dir/'waiting_epoch_seen').touch()
            time.sleep(max(0,.02-(time.monotonic()-before)))
        assert done,'Timed out waiting for the post-reset episode'
    finally:
        collector.save_and_cleanup()
    import av
    import pyarrow.parquet as pq
    assert exporter.meta.total_episodes==2
    assert exporter.meta.info['discarded_episode_indices']==[0]
    frames=[];sim_times=[]
    for i,epoch in enumerate((first_epoch,last_epoch)):
        rows=pq.read_table(destination/f'data/chunk-000/episode_{i:06d}.parquet').to_pydict()
        frames.append(len(rows['timestamp']))
        assert frames[-1]==frames_by_epoch[epoch] and frames[-1]>=40
        stamps=np.array(rows['observation.tactile.sim_time_s']).ravel()
        assert np.all(np.diff(stamps)>=0),'A reset crossed an episode boundary'
        sim_times.append([float(stamps[0]),float(stamps[-1])])
        for camera in ('ego_view','left_wrist','right_wrist'):
            video=destination/f'videos/chunk-000/observation.images.{camera}/episode_{i:06d}.mp4'
            with av.open(str(video)) as stream:
                assert sum(1 for _ in stream.decode(video=0))==frames[-1]
    events=[json.loads(s) for s in (destination/'meta/simulation_sessions.jsonl').read_text().splitlines()]
    assert len({e['epoch'] for e in events})==3
    report=dict(status='passed',frames=frames,sim_times=sim_times,epochs=3,
                discarded=[0],six_videos_decoded=True,recording_blocked_while_waiting=True,
                episodes_do_not_span_resets=True)
    (args.output_dir/'collector_report.json').write_text(json.dumps(report,indent=2))


def gui(args):
    os.environ['MUJOCO_GL']='glfw'
    os.environ.pop('PYOPENGL_PLATFORM',None)
    args.output_dir.mkdir(parents=True,exist_ok=False)
    sender_log=open(args.output_dir/'publisher.log','w')
    collector_log=open(args.output_dir/'collector.log','w')
    sender=subprocess.Popen([str(ROOT/'.venv_teleop/bin/python'),'-u',str(HERE/'check_g1_sonic_teleop.py'),
        '--publisher','--output-dir',str(args.output_dir),'--port','15556','--feedback-port','15557'],
        stdin=subprocess.PIPE,stdout=sender_log,stderr=subprocess.STDOUT,text=True)
    sender.stdin.write('{"start":true}\n');sender.stdin.flush()
    collector=subprocess.Popen([str(ROOT/'.venv_data_collection/bin/python'),'-u',__file__,
        '--collector','--output-dir',str(args.output_dir)],stdout=collector_log,stderr=subprocess.STDOUT)
    import glfw
    import mujoco
    import g1_sonic_demo as demo
    from g1_viewer import G1Viewer
    original_pose=demo.initialize_pose
    original_sync=G1Viewer.sync
    original_start=demo.SonicProcess.__init__
    starts=[];processes=[];scenes=[];reset_keys=[];moved=False;displaced_fixtures=[]
    def initialize(env,backoff):
        original_pose(env,backoff)
        c=env.robots[0].composite_controller
        starts.append(c.data.qpos.copy());scenes.append(env)
        if len(starts)>1:np.testing.assert_array_equal(starts[-1],starts[0])
        assert c.transport is None and not c.wrist_recovery_started
    def start(process,*a,**kw):
        assert all(old.policy.poll() is not None and old.worker.poll() is not None for old in processes)
        original_start(process,*a,**kw);processes.append(process)
    def sync(viewer,*a,**kw):
        nonlocal moved
        original_sync(viewer,*a,**kw)
        index=len(starts)-1
        if index==0 and viewer.status.startswith('SONIC TELEOP'):
            if ((args.output_dir/'ready_to_reset').exists()
                    and viewer.data.time>=2.2 and index not in reset_keys):
                env=scenes[-1];joint=viewer.model.joint(env.objects['g1_block'].joints[0]).id
                adr=viewer.model.jnt_qposadr[joint]
                viewer.data.qpos[adr]+=.06
                for name, fixture in env.fixtures.items():
                    for joint_name in fixture.joints:
                        jid=viewer.model.joint(joint_name).id
                        if viewer.model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE:
                            continue
                        qa=viewer.model.jnt_qposadr[jid]
                        va=viewer.model.jnt_dofadr[jid]
                        viewer.data.qpos[qa:qa+3]+=[.1,-.1,.2]
                        viewer.data.qvel[va:va+6]=.2
                        displaced_fixtures.append(name)
                mujoco.mj_forward(viewer.model,viewer.data);moved=True
                reset_keys.append(index);viewer._key(viewer.window,glfw.KEY_R,0,glfw.PRESS,0)
        # Wait for the SUB reconnect before resetting an empty waiting session;
        # a PUB message from a session closed immediately need not be delivered.
        elif index==1 and index not in reset_keys and (args.output_dir/'waiting_epoch_seen').exists():
            reset_keys.append(index);viewer._key(viewer.window,glfw.KEY_R,0,glfw.PRESS,0)
        elif index==2 and (args.output_dir/'collector_report.json').exists():
            viewer._key(viewer.window,glfw.KEY_ESCAPE,0,glfw.PRESS,0)
        assert index<=2,'Unexpected extra reset'
        if collector.poll() is not None and collector.returncode:
            raise AssertionError('Collector failed; see collector.log')
    report={'status':'failed'}
    try:
        with patch.object(demo,'initialize_pose',initialize),patch.object(demo.SonicProcess,'__init__',start),patch.object(G1Viewer,'sync',sync):
            demo.main(['--teleop-source','external','--publish-data','--duration','15','--wait-timeout','60',
                       '--layout',str(args.layout),'--style',str(args.style),
                       '--output-dir',str(args.output_dir/'simulation')])
        assert collector.wait(timeout=20)==0
        assert len(starts)==3 and reset_keys==[0,1] and moved
        if args.layout==0:
            assert len(displaced_fixtures)==31,displaced_fixtures
        for name,status in (('report.json','reset'),('resets/001/report.json','reset'),('resets/002/report.json','passed')):
            state=json.loads((args.output_dir/'simulation'/name).read_text())
            assert state['status']==status,(name,state.get('error'))
        assert all(p.policy.poll() is not None and p.worker.poll() is not None for p in processes)
        report.update(status='passed',active_reset_trigger='keyboard',
                      waiting_R=True,
                      scene_initial_states_identical=True,
                      moved_block_restored=True,new_sonic_and_dds_processes_each_reset=True,
                      displaced_free_fixtures_restored=displaced_fixtures,
                      layout=args.layout,style=args.style,
                      old_processes_closed=True,collector=json.loads((args.output_dir/'collector_report.json').read_text()))
    except BaseException as exc:
        report['error']=str(exc);raise
    finally:
        for process in (collector,sender):
            if process.poll() is None:
                process.terminate()
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:process.kill();process.wait()
        sender.stdin.close();sender_log.close();collector_log.close()
        (args.output_dir/'reset_report.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collector',action='store_true')
    parser.add_argument('--lifecycle',action='store_true')
    parser.add_argument('--layout',type=int,default=1)
    parser.add_argument('--style',type=int,default=1)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    args.output_dir=args.output_dir.resolve()
    if args.lifecycle:lifecycle(args)
    elif args.collector:collect(args)
    else:gui(args)
