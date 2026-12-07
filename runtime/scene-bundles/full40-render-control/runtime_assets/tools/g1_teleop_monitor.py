"""Bounded, read-only SONIC input monitoring for the simulation DDS bridge.

Keep a separate latest-value socket for each tracking/state topic. Commands are
events: they retain their queue and a stop stays latched even after later starts.
These subscriptions do not affect SONIC or the data exporter's subscriptions.
"""
import json
import math
import struct
import time

import zmq


def scalar_fields(raw, topic, wanted):
    """Validate the wire layout; unpack only the last scalar of requested fields."""
    if not raw.startswith(topic):
        raise ValueError('Unexpected SONIC topic')
    offset = len(topic) + 1280
    header = json.loads(raw[len(topic):offset].rstrip(b'\0'))
    if header.get('endian', 'le') != 'le':
        raise ValueError('Unsupported SONIC byte order')
    formats = {'f32': '<f', 'f64': '<d', 'i32': '<i', 'i64': '<q', 'u8': '<B', 'bool': '<?'}
    values = {}
    for field in header['fields']:
        fmt = formats[field['dtype']]
        size = struct.calcsize(fmt)
        shape = field['shape']
        if any(not isinstance(n, int) or n < 0 for n in shape):
            raise ValueError('Invalid SONIC field shape')
        count = math.prod(shape)
        end = offset + count * size
        if end > len(raw):
            raise ValueError('Truncated SONIC payload')
        if field['name'] in wanted and count:
            values[field['name']] = struct.unpack_from(fmt, raw, end - size)[0]
        offset = end
    return values


class TeleopMonitor:
    def __init__(self, endpoint, context=None):
        context = context or zmq.Context.instance()
        self.sockets = {}
        for topic in (b'command', b'planner', b'pose', b'manager_state'):
            sub = context.socket(zmq.SUB)
            sub.setsockopt(zmq.LINGER, 0)
            sub.setsockopt(zmq.SUBSCRIBE, topic)
            if topic != b'command':
                # Never conflate mixed topics or one-shot command events.
                sub.setsockopt(zmq.CONFLATE, 1)
            sub.connect(endpoint)
            self.sockets[topic] = sub
        self.last_planner = self.last_pose = -1e20
        self.selected = 1
        self.stop = False
        self.packets = 0
        self.manager_mode = -1
        self.last_manager = -1e20
        self.last_frame = None
        self.next_poll = 0.

    def poll(self):
        now = time.monotonic()
        if now < self.next_poll:
            return
        self.next_poll = now + .01  # Monitoring at 100 Hz; DDS still runs at 500 Hz.
        for topic, sub in self.sockets.items():
            for _ in range(8 if topic == b'command' else 1):
                try:
                    raw = sub.recv(zmq.NOBLOCK)
                except zmq.Again:
                    break
                try:
                    values = scalar_fields(raw, topic, {'planner', 'stop', 'frame_index', 'stream_mode'})
                    if topic == b'command':
                        selected, stop = int(values['planner']), bool(values['stop'])
                        self.selected = selected
                        self.stop = self.stop or stop
                    elif topic == b'planner':
                        self.last_planner = now
                    elif topic == b'pose':
                        frame = int(values['frame_index'])
                        if frame != self.last_frame:
                            self.last_frame = frame
                            self.last_pose = now
                    else:
                        self.manager_mode = int(values['stream_mode'])
                        self.last_manager = now
                    self.packets += 1
                except (ValueError, KeyError, IndexError, TypeError, struct.error):
                    continue

    def snapshot(self):
        now = time.monotonic()
        # A cached Menu-pause flag must never mask a disconnected manager.
        mode = self.manager_mode if now - self.last_manager <= 1. else -1
        return [now - self.last_planner, now - self.last_pose, self.selected,
                int(self.stop), self.packets, mode]

    def close(self):
        for sub in self.sockets.values():
            sub.close()
