"""Regression checks using SONIC's real wire format and manager state machine.

Run with SONIC's .venv_sim Python; no DDS, headset or GPU is required.
"""
import ast
from enum import Enum
from pathlib import Path
import sys
import time
from types import ModuleType, SimpleNamespace
import unittest

import numpy as np
import zmq

ROOT = Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl')
sys.path.insert(0, str(ROOT))
from gear_sonic.utils.teleop.zmq.zmq_planner_sender import (
    build_command_message, build_planner_message, pack_pose_message)
from g1_sonic_pico import pace_manager_state
from g1_teleop_monitor import TeleopMonitor, scalar_fields


class MonitorTest(unittest.TestCase):
    def test_real_manager_idle_pause_and_recording_edges(self):
        # Execute the installed manager loop unchanged, replacing only hardware
        # and heavy streamers. Their early-return path deliberately has no sleep.
        path = ROOT / 'gear_sonic/scripts/pico_manager_thread_server.py'
        tree = ast.parse(path.read_text())
        nodes = [n for n in tree.body if getattr(n, 'name', '') in ('StreamMode', 'run_pico_manager')]
        self.assertEqual(len(nodes), 2)
        module = ModuleType('test_pico_manager')
        now = [0.]; tick = [0]; messages = []
        def sleep(delay): now[0] += delay
        def buttons():
            tick[0] += 1
            if tick[0] > 80: raise KeyboardInterrupt
            if tick[0] == 20: return True, True, True, True
            if tick[0] == 30: return True, False, True, False
            return tick[0] in (65, 66), tick[0] in (70, 71), False, False
        class Stub:
            def __init__(self, *a, **kw): pass
            def start(self): pass
            def stop(self): pass
            def close(self): pass
            def get_latest(self): return None
            def reset_yaw(self): pass
            def on_mode_exit(self): pass
            def run_once(self, *a): pass
        pub = SimpleNamespace(bind=lambda *a: None, close=lambda: None,
                              send=lambda raw: messages.append((now[0], raw)))
        context = SimpleNamespace(socket=lambda *a: pub, term=lambda: None)
        module.__dict__.update(Enum=Enum, np=np, print=lambda *a, **kw: None,
            time=SimpleNamespace(sleep=sleep), zmq=SimpleNamespace(PUB=1, Context=lambda: context),
            subprocess=SimpleNamespace(Popen=lambda *a: None),
            xrt=SimpleNamespace(init=lambda: None, is_body_data_available=lambda: True),
            PicoReader=Stub, ThreePointPose=Stub, PoseStreamer=Stub, PlannerStreamer=Stub,
            LocomotionMode=[], get_abxy_buttons=buttons,
            get_controller_inputs=lambda: (40 <= tick[0] < 60, 0, 0,
                                           int(tick[0] in (65, 66, 70, 71)), 0),
            get_axis_clicks=lambda: (False, False),
            build_command_message=build_command_message, pack_pose_message=pack_pose_message)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), module.__dict__)
        pace_manager_state(module, clock=lambda: now[0], sleep=sleep)
        module.run_pico_manager()
        states = [(t, scalar_fields(raw, b'manager_state',
                  {'stream_mode', 'toggle_data_collection', 'toggle_data_abort'}))
                  for t, raw in messages if raw.startswith(b'manager_state')]
        self.assertEqual(len(states), 80)
        self.assertGreaterEqual(min(np.diff([t for t, _ in states])), .02 - 1e-12)
        self.assertEqual({v['stream_mode'] for _, v in states}, {0, 1, 2, 4})
        self.assertEqual(sum(v['toggle_data_collection'] for _, v in states), 1)
        self.assertEqual(sum(v['toggle_data_abort'] for _, v in states), 1)
        self.assertEqual(sum(raw.startswith(b'command') for _, raw in messages), 3)

    def test_burst_latest_state_stop_and_tracking_freshness(self):
        context = zmq.Context()
        pub = context.socket(zmq.PUB)
        pub.setsockopt(zmq.LINGER, 0)
        pub.setsockopt(zmq.SNDHWM, 30000)
        endpoint = 'inproc://teleop-monitor-regression'
        pub.bind(endpoint)
        monitor = TeleopMonitor(endpoint, context)
        def spin_until(predicate):
            deadline = time.monotonic() + 1.
            while time.monotonic() < deadline:
                monitor.poll()
                if predicate(): return
                time.sleep(.002)
            self.fail('Monitor did not observe the latest published state')
        def pose(frame):
            return pack_pose_message({'joint_pos': np.zeros((5, 29), dtype='f4'),
                                      'frame_index': np.arange(frame, frame + 5, dtype='i8')})
        try:
            time.sleep(.02)
            for mode in range(10000):
                pub.send(pack_pose_message({'stream_mode': np.array([mode], dtype='i4')},
                                           topic='manager_state'))
            pub.send(build_planner_message(0, [0, 0, 0], [1, 0, 0]))
            pub.send(pose(100))
            pub.send(build_command_message(True, False, False))
            # A single stop must survive a later start and unrelated state bursts.
            pub.send(build_command_message(False, True, False))
            pub.send(build_command_message(True, False, True))
            spin_until(lambda: monitor.manager_mode == 9999 and monitor.stop
                       and monitor.last_frame == 104)
            self.assertEqual(monitor.selected, 1)
            self.assertLess(monitor.packets, 30)  # Backlog was not decoded/drained.
            last_pose = monitor.last_pose
            last_planner = monitor.last_planner
            for _ in range(12):
                pub.send(pose(100))
                pub.send(pack_pose_message({'stream_mode': np.array([4], dtype='i4')},
                                           topic='manager_state'))
                monitor.poll()
                time.sleep(.01)
            self.assertEqual(monitor.last_pose, last_pose)
            self.assertEqual(monitor.last_planner, last_planner)
            self.assertGreater(monitor.snapshot()[1], .1)
            pub.send(pose(101)[:-1])  # Truncation must not refresh tracking.
            time.sleep(.02); monitor.poll()
            self.assertEqual(monitor.last_pose, last_pose)
            pub.send(pose(101))
            spin_until(lambda: monitor.last_frame == 105)
            self.assertGreater(monitor.last_pose, last_pose)
            self.assertTrue(monitor.stop)
        finally:
            monitor.close(); pub.close(); context.term()


if __name__ == '__main__':
    unittest.main()
