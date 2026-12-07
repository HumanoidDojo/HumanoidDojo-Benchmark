"""Bounded passive ZMQ timing observer; never creates a PICO SDK client."""
import argparse
import json
from pathlib import Path
import subprocess
import threading
import time


def main():
    import msgpack
    import zmq
    from g1_pose_trace import pose_fields
    from g1_teleop_monitor import scalar_fields
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seconds', type=float, default=30)
    parser.add_argument('--packet-trace', action='store_true', help='Passively capture PICO/service traffic with sudo tcpdump')
    parser.add_argument('--wifi-scan-monitor', action='store_true', help='Observe existing wpa_supplicant scan signals without requesting a scan')
    args = parser.parse_args()
    if not 0 < args.seconds <= 60: parser.error('seconds must be in (0,60]')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    context = zmq.Context()
    poller = zmq.Poller()
    sockets = {}
    for name, port, topic in [('camera',15555,b''),('tactile',15558,b'dex3_tactile '),('pose',15556,b'pose'),('manager',15556,b'manager_state')]:
        sock = context.socket(zmq.SUB)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVHWM, 1000)
        sock.setsockopt(zmq.SUBSCRIBE, topic)
        sock.connect(f'tcp://127.0.0.1:{port}')
        poller.register(sock, zmq.POLLIN)
        sockets[sock] = name
    counts = dict.fromkeys(sockets.values(),0)
    scan_process = scan_thread = None
    if args.wifi_scan_monitor:
        scan_process = subprocess.Popen(['sudo','-n','timeout','--signal=INT',str(args.seconds+2),
            'stdbuf','-oL','gdbus','monitor','--system','--dest','fi.w1.wpa_supplicant1',
            '--object-path','/fi/w1/wpa_supplicant1/Interfaces/0'],stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,text=True)
        def collect_scans():
            with args.output.with_suffix('.wifi.jsonl').open('x') as log:
                for line in scan_process.stdout:
                    if any(key in line for key in ('Scanning','ScanDone','error','Error','Monitoring','owned')):
                        log.write(json.dumps(dict(unix_s=time.time(),line=line.strip()))+'\n');log.flush()
        scan_thread=threading.Thread(target=collect_scans,daemon=True)
        scan_thread.start()
    packet_process = packet_errors = None
    if args.packet_trace:
        packet_errors = args.output.with_suffix('.tcpdump.log').open('w')
        packet_process = subprocess.Popen(['sudo','-n','timeout','--signal=INT',str(args.seconds+2),
            'tcpdump','-i','any','-U','-s','0','-Z','wbc','-w',str(args.output.with_suffix('.pcap')),
            'tcp port 63901 or (host 127.0.0.1 and tcp port 60061)'],
            stdout=subprocess.DEVNULL,stderr=packet_errors)
        time.sleep(.3)
        if packet_process.poll() is not None:
            packet_errors.close()
            for sock in sockets: sock.close()
            context.term()
            raise RuntimeError('Packet capture failed; see tcpdump log')
    start = last_poll = time.monotonic()
    print('Passive observation started', flush=True)
    try:
        with args.output.open('x') as out:
            out.write(json.dumps(dict(event='start',unix_s=time.time(),mono_s=start))+'\n')
            while time.monotonic()-start < args.seconds:
                ready = poller.poll(5)
                now = time.monotonic()
                poll_gap = (now-last_poll)*1000
                last_poll = now
                for sock, _ in ready:
                    raw = sock.recv()
                    name = sockets[sock]
                    record = dict(event=name,unix_s=time.time(),mono_s=time.monotonic(),bytes=len(raw),poll_gap_ms=poll_gap)
                    if name == 'camera':
                        record['timestamps'] = msgpack.unpackb(raw,raw=False)['timestamps']
                    elif name == 'tactile':
                        packet = json.loads(raw.split(b' ',1)[1])
                        record.update({k:packet[k] for k in ('source_unix_s','sim_time_s','simulation_epoch','simulation_state','image_unix_s','kind') if k in packet})
                    elif name == 'pose':
                        record.update(pose_fields(raw))
                    else:
                        record.update(scalar_fields(raw,b'manager_state',{'stream_mode'}))
                    out.write(json.dumps(record)+'\n')
                    counts[name] += 1
            out.write(json.dumps(dict(event='end',unix_s=time.time(),mono_s=time.monotonic(),counts=counts))+'\n')
    finally:
        for sock in sockets: sock.close()
        context.term()
        if packet_process is not None:
            packet_process.wait(timeout=args.seconds+5)
            packet_errors.close()
        if scan_process is not None:
            scan_process.wait(timeout=args.seconds+5)
            scan_thread.join(timeout=2)
    print(json.dumps(counts),flush=True)


if __name__ == '__main__': main()
