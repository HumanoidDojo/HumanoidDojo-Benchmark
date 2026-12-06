"""GUI / SONIC / DDS pause-reconnect check with a persistent LeRobot collector.

Synthetic planner input is interrupted twice. Check frozen physics, automatic
recovery in the same scene, independent recording episodes, and remote stop
while waiting the second time. No headset or real robot is used.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl')


def collect(args):
    sys.path.insert(0,str(ROOT))
    import gear_sonic.scripts.run_data_exporter as native
    from g1_sonic_data_exporter import collector_class,extended_schema
    from g1_tactile import PREFIX
    model=native.get_g1_robot_model()
    config=native.poll_robot_config_zmq('127.0.0.1',15557,90)
    features,modality=extended_schema(native,model,16,wrist_cameras=True)
    exporter=native.Gr00tDataExporter.create(save_root=args.output_dir/'dataset',fps=50,
        features=features,modality_config=modality,task='tracking wait and reconnect',script_config=config)
    c=collector_class(native)(camera_host='127.0.0.1',camera_port=15555,
        data_exporter=exporter,robot_model=model,frequency=50,sonic_data_zmq_port=15556,
        state_zmq_port=15557,tactile_endpoint='tcp://127.0.0.1:15558',tactile_source='mujoco_contact')
    first_started=False;waiting_seen=False;resumed_started=False;done=False
    deadline=time.monotonic()+150
    try:
        while time.monotonic()<deadline:
            before=time.monotonic()
            c._poll_state_zmq();c._poll_sonic_zmq_messages()
            message=c._image_subscriber.read()
            if message is not None:c.latest_image_msg=message
            if c.simulation_state=='tracking_wait':
                waiting_seen=True
                assert c._episode_state.get_state()==c._episode_state.IDLE
                assert exporter.meta.info['discarded_episode_indices']==[0]
                c._manager_toggle_dc=True;c._check_recording_commands()
                assert c._episode_state.get_state()==c._episode_state.IDLE
            elif c.simulation_state=='running':
                if not first_started or (waiting_seen and not resumed_started):
                    assert c._episode_state.get_state()==c._episode_state.IDLE
                    c._manager_toggle_dc=True;c._check_recording_commands()
                    started=c._episode_state.get_state()==c._episode_state.RECORDING
                    if waiting_seen:resumed_started=started
                    else:first_started=started
                c._add_data_frame()
                if exporter.episode_buffer['size']>=40:
                    if not waiting_seen:(args.output_dir/'ready_to_pause').touch()
                    else:
                        c._manager_toggle_dc=True;c._check_recording_commands()
                        c._add_data_frame();done=True;break
            time.sleep(max(0,.02-(time.monotonic()-before)))
        assert done,'Timed out waiting for a post-reconnect episode'
    finally:
        c.save_and_cleanup()
    import av
    import pyarrow.parquet as pq
    assert exporter.meta.total_episodes==2
    assert exporter.meta.info['discarded_episode_indices']==[0]
    counts=[]
    for i in range(2):
        rows=pq.read_table(exporter.root/f'data/chunk-000/episode_{i:06d}.parquet').to_pydict()
        counts.append(len(rows['timestamp']))
        assert counts[-1]>=40 and np.array(rows[PREFIX+'valid']).all()
        for name in ('ego_view','left_wrist','right_wrist'):
            video=exporter.root/f'videos/chunk-000/observation.images.{name}/episode_{i:06d}.mp4'
            with av.open(str(video)) as stream:
                assert sum(1 for _ in stream.decode(video=0))==counts[-1]
    events=[json.loads(s) for s in (exporter.root/'meta/simulation_sessions.jsonl').read_text().splitlines()]
    assert len({e['epoch'] for e in events})==1,'Reconnected by resetting instead of continuing'
    assert any(e['state']=='tracking_wait' for e in events)
    assert sum(e['state']=='running' for e in events)==2
    report=dict(status='passed',frames=counts,one_simulation_epoch=True,six_videos_decoded=True,
                waiting_recording_blocked=True,interrupted_episode_discarded=True,
                post_reconnect_episode_saved=True)
    (args.output_dir/'collector_report.json').write_text(json.dumps(report,indent=2))


def gui(args):
    os.environ['MUJOCO_GL']='glfw';os.environ.pop('PYOPENGL_PLATFORM',None)
    args.output_dir.mkdir(parents=True,exist_ok=False)
    publisher_log=open(args.output_dir/'publisher.log','w')
    collector_log=open(args.output_dir/'collector.log','w')
    publisher=subprocess.Popen([str(ROOT/'.venv_teleop/bin/python'),'-u',
        str(HERE/'check_g1_sonic_teleop.py'),'--publisher','--output-dir',str(args.output_dir),
        '--port','15556','--feedback-port','15557'],stdin=subprocess.PIPE,
        stdout=publisher_log,stderr=subprocess.STDOUT,text=True)
    def send(**values):publisher.stdin.write(json.dumps(values)+'\n');publisher.stdin.flush()
    send(start=True)
    collector=subprocess.Popen([str(ROOT/'.venv_data_collection/bin/python'),'-u',__file__,
        '--collector','--output-dir',str(args.output_dir)],stdout=collector_log,stderr=subprocess.STDOUT)
    import g1_sonic_demo as demo
    from g1_viewer import G1Viewer
    sync_original=G1Viewer.sync
    viewers=[];pauses=[];first_interrupted=False;second_interrupted=False;resumed=False
    resume_sent=False;stop_sent=False
    def sync(viewer,*a,**kw):
        nonlocal first_interrupted,second_interrupted,resumed,resume_sent,stop_sent
        sync_original(viewer,*a,**kw)
        if viewer not in viewers:viewers.append(viewer)
        assert len(viewers)==1,'Window was destroyed/recreated during a tracking wait'
        if viewer.status.startswith('Tracking lost'):
            index=1 if second_interrupted else 0
            if len(pauses)==index:
                pauses.append(dict(start=time.monotonic(),sim_time=float(viewer.data.time),
                    qpos=viewer.data.qpos.copy(),qvel=viewer.data.qvel.copy(),samples=0))
            snapshot=pauses[index]
            assert viewer.data.time==snapshot['sim_time']
            np.testing.assert_array_equal(viewer.data.qpos,snapshot['qpos'])
            np.testing.assert_array_equal(viewer.data.qvel,snapshot['qvel'])
            snapshot['samples']+=1
            if time.monotonic()-snapshot['start']>=1.:
                if index==0 and not resume_sent:send(pause=False);resume_sent=True
                elif index==1 and not stop_sent:send(pause=False,stop=True);stop_sent=True
        elif viewer.status.startswith('SONIC TELEOP'):
            if not first_interrupted and (args.output_dir/'ready_to_pause').exists() and viewer.data.time>=2.2:
                send(start=False,pause=True);first_interrupted=True
            elif resume_sent:
                resumed=True
                assert viewer.data.time>pauses[0]['sim_time']
                if (args.output_dir/'collector_report.json').exists() and not second_interrupted:
                    send(pause=True);second_interrupted=True
        if collector.poll() is not None and collector.returncode:
            raise AssertionError('Collector failed; see collector.log')
    report=dict(status='failed')
    try:
        with patch.object(G1Viewer,'sync',sync):
            demo.main(['--teleop-source','external','--publish-data','--duration','20','--wait-timeout','60',
                       '--tracking-loss','wait',
                       '--output-dir',str(args.output_dir/'simulation')])
        assert collector.wait(timeout=20)==0
        state=json.loads((args.output_dir/'simulation/report.json').read_text())
        assert state['status']=='stopped' and state['reason']=='Remote stop received'
        assert state['tracking_loss_policy']=='wait'
        assert len(state['tracking_waits'])==2
        assert state['tracking_waits'][0]['resumed'] and not state['tracking_waits'][1]['resumed']
        assert all(p['samples']>10 for p in pauses) and resumed and stop_sent
        assert state['max_gui_physics_lag_s']<.25
        report.update(status='passed',physics_frozen_during_wait=True,window_preserved=True,
            same_scene_resumed=True,remote_stop_while_waiting=True,
            tracking_waits=state['tracking_waits'],max_physics_lag_s=state['max_gui_physics_lag_s'],
            collector=json.loads((args.output_dir/'collector_report.json').read_text()))
    except BaseException as exc:
        report['error']=str(exc);raise
    finally:
        for process in (collector,publisher):
            if process.poll() is None:
                process.terminate()
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:process.kill();process.wait()
        publisher.stdin.close();publisher_log.close();collector_log.close()
        (args.output_dir/'report.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collector',action='store_true')
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    args.output_dir=args.output_dir.resolve()
    if args.collector:collect(args)
    else:gui(args)
