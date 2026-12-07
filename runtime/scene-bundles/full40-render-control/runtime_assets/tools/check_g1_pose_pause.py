"""Offline checks for native Menu pause and tap toggle, without hardware."""
import contextlib
import io
from collections import deque
import unittest
from enum import IntEnum
from types import SimpleNamespace

from g1_sonic_pico import install_menu_toggle
# Reuse current strict-pause tests; normal tracking and wire checks stay independent.
from test_g1_sim_pause import NativePosePauseTests as PauseTest
from test_g1_sim_pause import SimulationPauseControlTests as PauseControlTest
from unittest.mock import patch

import numpy as np
import zmq

import g1_sonic_demo as demo
import g1_teleop_monitor as monitoring

class Clock:
    def __init__(self):
        self.now = self.start = 100.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds
        if self.now - self.start > 10:
            raise AssertionError('Pause did not finish within 10 seconds of fake time')

    @property
    def elapsed(self):
        return self.now - self.start

def response(mode, pose_age=.01, *, stop=False, selected=0, planner_age=10., q=.8, ff=.5):
    result = np.zeros(225, dtype='<f8')
    motors=result[:215].reshape(43,5)
    motors[:,0]=q
    motors[:,2]=40.
    motors[:,3]=2.
    motors[:,4]=ff
    result[219:] = [planner_age, pose_age, selected, int(stop), 1., mode]
    return result

class IndependentTransportTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.clock_patch = patch.object(demo, 'time', self.clock)
        self.clock_patch.start()
        self.addCleanup(self.clock_patch.stop)
        self.output = contextlib.redirect_stdout(io.StringIO())
        self.output.__enter__()
        self.addCleanup(self.output.__exit__, None, None, None)
        self.state = np.zeros(174, dtype=float)
        self.state[0] = 7.
        self.pause_calls = []
        self.resume_calls = []
        self.exchanges = []

    def advance(self, seconds=.02):
        self.clock.now += seconds
        self.state[0] += seconds

    def process(self, schedule, *, policy='stop'):
        sonic = demo.SonicProcess.__new__(demo.SonicProcess)
        sonic.teleop = sonic.started = True
        sonic.pico = sonic.policy = None
        sonic.wall_anchor = self.clock.start
        sonic.sim_anchor = self.state[0]
        sonic.teleop_status = None
        sonic.input_selected = 0
        sonic.input_since = self.clock.start
        sonic.tracking_loss = policy
        sonic.pose_pauses = []
        sonic.tracking_waits = []
        sonic._native_pose_pause = None
        sonic.on_pose_pause = lambda: self.pause_calls.append(self.clock.elapsed)
        sonic.on_pose_resume = lambda: self.resume_calls.append(self.clock.elapsed)
        sonic.on_tracking_wait = sonic.on_tracking_resume = None

        def exchange(state, pace=True):
            self.assertIs(state, self.state)
            self.exchanges.append((self.clock.elapsed, pace))
            result = schedule(self.clock.elapsed).copy()
            sonic.teleop_status = result[219:225].copy()
            if sonic.teleop_status[3]:
                raise demo.TeleopStopped('Remote stop received')
            return result
        sonic._exchange_once = exchange
        return sonic





    def test_normal_tracking_loss_keeps_stop_policy(self):
        sonic=self.process(lambda t:response(1,pose_age=1.1))
        self.advance(1.1)
        with self.assertRaises(demo.TeleopStopped):
            sonic.exchange(self.state)
        self.assertFalse(sonic.pose_pauses)

    def test_remote_stop_uses_unchanged_225_float_wire_decoder(self):
        packets = deque([response(4).tobytes(), response(4, stop=True).tobytes()])
        sent, reads = [], []

        def receive(size):
            reads.append(size)
            data = packets.popleft()
            self.assertEqual(len(data), size)
            return data

        sonic = self.process(lambda t: response(4))
        sonic._exchange_once = demo.SonicProcess._exchange_once.__get__(sonic)
        sonic.sock = SimpleNamespace(sendall=sent.append, recv=receive)
        np.testing.assert_array_equal(sonic._exchange_once(self.state), response(4))
        with self.assertRaisesRegex(demo.TeleopStopped, 'Remote stop'):
            sonic._exchange_once(self.state)
        self.assertEqual(reads, [225 * 8, 225 * 8])
        self.assertEqual(sent, [self.state.astype('<f8').tobytes()] * 2)
        self.assertEqual(len(sonic.teleop_status), 6)
        self.assertFalse(sonic.pose_pauses)

class InitializationTest(unittest.TestCase):
    def test_init_done_recognized_across_log_chunks(self):
        sonic = demo.SonicProcess.__new__(demo.SonicProcess)
        sonic.master = 123
        sonic.log_text = ''
        sonic.policy_log = io.StringIO()
        sonic.init_done = False
        with patch.object(demo.os, 'read', side_effect=[b'Boot\nInit ', b'Done\n', b'']):
            sonic.read_log()
        self.assertTrue(sonic.init_done)
        self.assertEqual(sonic.policy_log.getvalue(), 'Boot\nInit Done\n')

    def test_other_logs_do_not_claim_initialized(self):
        sonic = demo.SonicProcess.__new__(demo.SonicProcess)
        sonic.master = 123
        sonic.log_text = ''
        sonic.policy_log = io.StringIO()
        sonic.init_done = False
        with patch.object(demo.os, 'read', side_effect=[b'Loading policy\n', b'']):
            sonic.read_log()
        self.assertFalse(sonic.init_done)

class MenuToggleTest(unittest.TestCase):
    def test_tap_toggle_preserves_other_inputs_and_native_mode_messages(self):
        class Mode(IntEnum):
            POSE=1
            POSE_PAUSE=4
        physical=[False]
        manager=SimpleNamespace(StreamMode=Mode,
            get_controller_inputs=lambda:(physical[0],.25,False,.7),
            pack_pose_message=lambda data,topic='pose',version=3:(data,topic,version))
        install_menu_toggle(manager)
        def publish(mode):
            data={'stream_mode':[mode]}
            self.assertEqual(manager.pack_pose_message(data,topic='manager_state'),
                             (data,'manager_state',3))
        def read(down,expected):
            physical[0]=down
            self.assertEqual(manager.get_controller_inputs(),(expected,.25,False,.7))
        publish(1)
        read(True,True)
        publish(4)
        read(True,True)  # Holding does not retrigger.
        read(False,True)  # Release remains paused.
        read(True,False)  # Second press resumes native POSE.
        publish(1)
        read(True,False)
        read(False,False)
        read(True,True)  # A new pause is possible.
        publish(4)
        read(False,True)
        publish(2)  # Leaving POSE clears the latch.
        read(True,False)  # Menu in planner cannot latch a future pause.
        publish(1)
        read(True,False)
        read(False,False)
        read(True,True)

class HeartbeatTest(unittest.TestCase):
    def test_manager_mode_expires_without_changing_six_value_wire(self):
        clock = Clock()
        context = zmq.Context()
        monitor = monitoring.TeleopMonitor('inproc://pose-pause-heartbeat', context)
        try:
            with patch.object(monitoring, 'time', clock):
                monitor.manager_mode = 4
                monitor.last_manager = clock.monotonic()
                monitor.last_pose = clock.monotonic() - 2.
                first = monitor.snapshot()
                self.assertEqual(len(first), 6)
                self.assertEqual(first[5], 4)
                self.assertGreater(first[1], 1.)
                clock.sleep(1.001)
                self.assertEqual(monitor.snapshot()[5], -1)
                self.assertEqual(monitor.manager_mode, 4)
                monitor.last_manager = clock.monotonic()
                self.assertEqual(monitor.snapshot()[5], 4)
        finally:
            monitor.close()
            context.term()

if __name__ == '__main__':
    unittest.main(verbosity=2)
