"""Inject SDK, compute and collector delays; use native SONIC packets, no robot."""
import argparse
from collections import defaultdict, deque
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import zmq

from g1_pose_trace import TraceWriter, PoseArrivalObserver, install_pico_trace, pose_fields
from analyze_g1_pose_trace import summarize
from g1_sonic_data_exporter import ROOT, collector_class


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(ROOT))
    import gear_sonic.scripts.run_data_exporter as native
    from gear_sonic.utils.teleop.zmq.zmq_planner_sender import pack_pose_message
    context=zmq.Context()
    publisher=context.socket(zmq.PUB); publisher.setsockopt(zmq.LINGER,0)
    port=publisher.bind_to_random_port('tcp://127.0.0.1')
    receiver=context.socket(zmq.SUB);receiver.setsockopt(zmq.LINGER,0)
    receiver.setsockopt(zmq.SUBSCRIBE,b'pose');receiver.connect(f'tcp://127.0.0.1:{port}')
    capture=TraceWriter(out/'collector.jsonl')
    observer=PoseArrivalObserver(f'tcp://127.0.0.1:{port}',capture)
    sdk=SimpleNamespace(stamp=1, get_body_joints_pose=lambda:np.zeros((24,7)))
    sdk.get_time_stamp_ns=lambda:sdk.stamp
    compute_delay=[0.]
    def compute(*args):time.sleep(compute_delay[0])
    class Reader:
        sample=None
        def get_latest(self):return self.sample
    class VR:
        def process_smpl_pose(self):pass
    class Socket:
        def __init__(self):self.payloads=[]
        def send(self,raw):self.payloads.append(raw);publisher.send(raw)
    class Streamer:
        def __init__(self,reader,socket):
            self.reader=reader;self.socket=socket;self.step=0
            self.prev_stamp_ns=self.next_target_ns=None
            self.frame_buffer=defaultdict(lambda:deque(maxlen=5))
        def run_once(self):
            sample=self.reader.get_latest()
            if sample is None:return
            manager.compute_from_body_poses()
            manager.compute_hand_joints_from_inputs()
            if self.prev_stamp_ns is not None and sample['timestamp_ns']<=self.prev_stamp_ns:return
            manager.ThreePointPose().process_smpl_pose()
            self.frame_buffer['frame_index'].append(self.step)
            data=dict(smpl_joints=np.zeros((1,24,3),dtype='f4'), smpl_pose=np.zeros((1,21,3),dtype='f4'),
                      body_quat_w=np.array([[1,0,0,0]],dtype='f4'), joint_pos=np.zeros((1,29),dtype='f4'),
                      frame_index=np.array([self.step],dtype='i8'),
                      timestamp_realtime=np.array([sample['timestamp_realtime']],dtype='f8'),
                      timestamp_monotonic=np.array([sample['timestamp_monotonic']],dtype='f8'))
            self.socket.send(pack_pose_message(data))
            self.prev_stamp_ns=sample['timestamp_ns'];self.step+=1
    manager=SimpleNamespace(xrt=sdk,PicoReader=Reader,PoseStreamer=Streamer,ThreePointPose=VR,
                            compute_from_body_poses=compute,compute_hand_joints_from_inputs=lambda:None)
    sender=install_pico_trace(manager,out/'sender.jsonl')
    reader=Reader();socket=Socket();streamer=manager.PoseStreamer(reader,socket)
    # Use the installed native parser and our actual duplicate-frame guard.
    Collector=collector_class(native)
    collector=Collector.__new__(Collector)
    collector.latest_sonic_msg=None;collector.pose_receive_monotonic=0.
    collector.pose_trace=capture;collector.last_pose_poll=None
    collector._sonic_zmq_socket=receiver;collector.telemetry=native.Telemetry()
    def sample():
        reader.sample=dict(timestamp_ns=manager.xrt.get_time_stamp_ns(),
            timestamp_realtime=time.time(),timestamp_monotonic=time.monotonic())
    try:
        time.sleep(.15)  # Allow ZMQ subscriptions to reach the test publisher.
        sample();streamer.run_once()
        deadline=time.monotonic()+2
        while collector.latest_sonic_msg is None and time.monotonic()<deadline:
            collector._poll_sonic_zmq_messages();time.sleep(.005)
        assert collector.latest_sonic_msg is not None,'Native collector received no test packet'
        assert pose_fields(socket.payloads[0])['frame_last']==0
        old=collector.latest_sonic_msg;last=collector.pose_receive_monotonic
        collector._handle_pose_message(socket.payloads[0])
        assert collector.latest_sonic_msg is old and collector.pose_receive_monotonic==last
        # Native early return must remain an early return with no packet/step increment.
        streamer.run_once();assert len(socket.payloads)==1 and streamer.step==1
        # The SDK is polled normally while its device timestamp freezes.
        start=time.monotonic()
        while time.monotonic()-start<.07:
            manager.xrt.get_time_stamp_ns();time.sleep(.001)
        sdk.stamp+=1;sample()
        compute_delay[0]=.065;streamer.run_once();compute_delay[0]=0.
        # Independent subscriber should see this packet before the deliberately delayed collector.
        time.sleep(.09);collector._poll_sonic_zmq_messages()
        assert collector.latest_sonic_msg['frame_index'][0]==1
        assert np.all(collector.latest_sonic_msg['smpl_joints']==0)
        assert socket.payloads[1].startswith(b'pose')
        capture.emit('capture_quality',quality_event='blocked',reason='SONIC pose stale/frozen (injected)')
    finally:
        observer.close();sender.close();capture.close();capture.close()
        receiver.close();publisher.close();context.term()
    records=[]
    for file in ('sender.jsonl','collector.jsonl'):
        records.extend(json.loads(line) for line in (out/file).read_text().splitlines())
    assert sender.error is None and capture.error is None
    gaps=[r for r in records if r['event']=='sdk_update_gap']
    assert any(r['gap_ms']>=65 and r['poll_gap_ms']<20 for r in gaps),gaps
    assert any(r.get('body_compute_ms',0)>=60 for r in records if r['event']=='pose_sent')
    assert any(r['event']=='pose_received' and r['repeated'] and not r['accepted'] for r in records)
    report=summarize(records,same_host=True)
    assert report['metrics']['observer_to_collector_ms']['max_ms']>=60,report
    assert report['pose_timeout_windows']
    report['status']='passed'
    report['scope']='Injected delays using native packet parser; not a real PICO reproduction'
    (out/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(status='passed',report=str(out/'report.json'),
        sdk_gap=gaps[-1],collector_delay=report['metrics']['observer_to_collector_ms']),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    main(parser.parse_args().output_dir)
