"""Read-only real Dex3 tactile subscriber; never publishes motor commands."""
import argparse
import json
from pathlib import Path
import queue
import sys
import time

from g1_tactile import SIDES, hand_state_packet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sonic-root', type=Path, required=True)
    parser.add_argument('--interface', required=True, help='Explicit robot DDS interface, e.g. enp3s0')
    parser.add_argument('--domain', type=int, default=0)
    parser.add_argument('--bind', default='tcp://127.0.0.1:15558')
    args = parser.parse_args()
    sys.path.insert(0, str(args.sonic_root / 'external_dependencies/unitree_sdk2_python'))
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandState_
    import zmq
    ChannelFactoryInitialize(args.domain, args.interface)
    pending = queue.Queue(maxsize=256)
    sequence = {side: 0 for side in SIDES}
    dropped = 0

    def callback(side):
        def receive(msg):
            nonlocal dropped
            sequence[side] += 1
            packet = hand_state_packet(side, msg, sequence[side])
            try:
                pending.put_nowait(packet)
            except queue.Full:
                dropped += 1
        return receive

    context = zmq.Context(); publisher = context.socket(zmq.PUB)
    publisher.setsockopt(zmq.SNDHWM, 32); publisher.setsockopt(zmq.LINGER, 0)
    subscribers = []
    try:
        publisher.bind(args.bind)
        for side in SIDES:
            sub = ChannelSubscriber(f'rt/dex3/{side}/state', HandState_)
            sub.Init(callback(side), 10); subscribers.append(sub)
        print(f'Passive Dex3 tactile DDS subscriber on {args.interface}; publishing {args.bind}', flush=True)
        last_status = 0.
        while True:
            try:
                packet = pending.get(timeout=.5)
            except queue.Empty:
                packet = None
            if packet is not None:
                # Python JSON preserves nonfinite SDK readings until the exporter
                # masks them; replacing them here would hide sensor failures.
                publisher.send(b'dex3_tactile ' + json.dumps(packet).encode())
            if time.monotonic() - last_status > 5:
                print(f'DDS packets={sequence}, queue drops={dropped}', flush=True)
                last_status = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        for sub in subscribers:
            sub.Close()
        publisher.close(); context.term()


if __name__ == '__main__':
    main()
