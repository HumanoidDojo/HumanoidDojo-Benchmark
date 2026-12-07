"""Exercise Python pause orchestration without native policies, DDS, or MuJoCo.

Run with the replay virtualenv (which supplies numpy):
  PYTHONDONTWRITEBYTECODE=1 /home/wbc/projects/humanoidbench/.venv/bin/python \
    -m unittest -v test_g1_sim_pause.py
All request/status writes are confined to temporary test directories.
"""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

import g1_sim_pause as pause
import g1_sonic_demo as demo


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds

    def advance(self, seconds=.05):
        self.now += seconds


def native_status(generation=1, paused=True, ticks=10, history=19, target=None, resume_held=False):
    return dict(ready=True, enabled=True, generation=generation, paused=paused,
                completed_control_ticks=ticks, history_index=history,
                resume_held=resume_held,
                body_q_target=[.25] * 29 if target is None else target)


def motor_command(target):
    command = np.zeros(225)
    command[:145:5] = target
    return command


class SimulationPauseControlTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.gate = pause.SimulationPauseControl(Path(self.tmp.name) / "gate")
        self.clock = FakeClock()
        self.patch = patch.object(pause, "time", self.clock)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def publish(self, status):
        self.gate.status_path.write_text(json.dumps(status))

    def paused_gate(self):
        status = native_status()
        self.gate.transition(True, lambda: self.publish(status))
        return status

    def held_resume(self):
        self.paused_gate()
        status = native_status(generation=2, paused=False, ticks=11, history=20, resume_held=True)
        return self.gate.transition(False, lambda: self.publish(status))

    def test_pause_requires_matching_generation_and_paused_ack(self):
        replies = iter([native_status(generation=0),
                        native_status(generation=1, paused=False), native_status()])
        pump = Mock(side_effect=lambda: self.publish(next(replies)))
        result = self.gate.transition(True, pump)
        self.assertEqual(pump.call_count, 3)
        self.assertEqual(result, native_status())
        self.assertEqual(self.gate.paused_status, result)
        self.assertEqual(json.loads(self.gate.request_path.read_text()),
                         {"generation": 1, "paused": True})

    def test_resume_requires_new_control_tick_and_current_generation(self):
        self.paused_gate()
        replies = iter([native_status(generation=2, paused=False, ticks=10),
                        native_status(generation=1, paused=False, ticks=11),
                        native_status(generation=2, paused=False, ticks=11, history=20),
                        native_status(generation=2, paused=False, ticks=11, history=20, resume_held=True)])
        pump = Mock(side_effect=lambda: self.publish(next(replies)))
        status = self.gate.transition(False, pump)
        self.assertEqual(pump.call_count, 4)
        self.assertEqual(status["completed_control_ticks"], 11)
        self.assertEqual(status["history_index"], 20)
        self.assertTrue(status["resume_held"])
        self.assertFalse((self.gate.directory / "release.json").exists())
        self.assertEqual(json.loads(self.gate.request_path.read_text()),
                         {"generation": 2, "paused": False})

    def test_resume_without_acknowledged_pause_rejected_without_request(self):
        pump = Mock()
        with self.assertRaisesRegex(RuntimeError, "has not acknowledged pause"):
            self.gate.transition(False, pump)
        pump.assert_not_called()
        self.assertEqual(json.loads(self.gate.request_path.read_text()),
                         {"generation": 0, "paused": False})

    def test_missing_pause_ack_times_out_without_resume(self):
        pump = Mock()
        with self.assertRaisesRegex(RuntimeError, "did not acknowledge pause"):
            self.gate.transition(True, pump, timeout=.006)
        self.assertGreater(pump.call_count, 1)
        self.assertIsNone(self.gate.paused_status)
        self.assertEqual(json.loads(self.gate.request_path.read_text())["paused"], True)

    def test_resume_ack_without_new_tick_times_out(self):
        self.paused_gate()
        with self.assertRaisesRegex(RuntimeError, "fresh resume action"):
            self.gate.transition(False,
                lambda: self.publish(native_status(generation=2, paused=False, ticks=10)), timeout=.006)

    def test_resume_rejects_more_than_one_new_control_tick(self):
        self.paused_gate()
        with self.assertRaises(RuntimeError):
            self.gate.transition(False, lambda: self.publish(
                native_status(generation=2, paused=False, ticks=12, history=21, resume_held=True)), timeout=.006)
        self.assertFalse((self.gate.directory / "release.json").exists())

    def test_resume_with_one_new_tick_but_without_hold_times_out(self):
        self.paused_gate()
        with self.assertRaises(RuntimeError):
            self.gate.transition(False, lambda: self.publish(
                native_status(generation=2, paused=False, ticks=11, history=20)), timeout=.006)
        self.assertFalse((self.gate.directory / "release.json").exists())

    def test_commit_atomically_releases_only_the_verified_generation(self):
        status = self.held_resume()
        destination = self.gate.directory / "release.json"
        replacements = []
        original_replace = Path.replace

        def record_replace(source, target):
            replacements.append((Path(source), Path(target), json.loads(Path(source).read_text())))
            self.assertFalse(destination.exists())
            return original_replace(source, target)

        with patch.object(Path, "replace", record_replace):
            self.gate.commit_resume(status)
        self.assertEqual(json.loads(destination.read_text()), {"generation": 2})
        self.assertEqual(len(replacements), 1)
        source, target, payload = replacements[0]
        self.assertNotEqual(source, destination)
        self.assertEqual(target, destination)
        self.assertEqual(payload, {"generation": 2})
        self.assertFalse(source.exists())
        self.assertIsNone(self.gate.paused_status)
        with self.assertRaises(RuntimeError):
            self.gate.commit_resume(status)

    def test_commit_rejects_stale_or_changed_current_ack_without_releasing(self):
        status = self.held_resume()
        changes = dict(generation=1, paused=True, resume_held=False,
                       completed_control_ticks=12, history_index=21,
                       body_q_target=[.250000000001] * 29)
        for key, value in changes.items():
            with self.subTest(key=key):
                self.publish({**status, key: value})
                with self.assertRaises(RuntimeError):
                    self.gate.commit_resume(status)
                self.assertFalse((self.gate.directory / "release.json").exists())

    def test_commit_rejects_status_from_an_earlier_attempt(self):
        old = self.held_resume()
        newer_pause = native_status(generation=3, ticks=11, history=20)
        self.gate.transition(True, lambda: self.publish(newer_pause))
        # Even a stale status file cannot authorize an old attempt's release.
        self.publish(old)
        with self.assertRaises(RuntimeError):
            self.gate.commit_resume(old)
        self.assertFalse((self.gate.directory / "release.json").exists())

    def test_commit_rejects_missing_status_without_releasing(self):
        status = self.held_resume()
        self.gate.status_path.unlink()
        with self.assertRaises(RuntimeError):
            self.gate.commit_resume(status)
        self.assertFalse((self.gate.directory / "release.json").exists())

    def test_disabled_native_gate_is_rejected(self):
        status = native_status()
        status["enabled"] = False
        self.publish(status)
        with self.assertRaisesRegex(RuntimeError, "not enabled"):
            self.gate.read_status()

    def test_held_gate_detects_changed_history_tick_generation_and_state(self):
        original = self.paused_gate()
        self.assertEqual(self.gate.verify_held(), original)
        changes = dict(generation=2, paused=False, resume_held=True,
                       completed_control_ticks=11, history_index=20,
                       body_q_target=[.250000000001] * 29)
        for key, value in changes.items():
            with self.subTest(key=key):
                self.publish({**original, key: value})
                with self.assertRaisesRegex(RuntimeError, "changed while paused: " + key):
                    self.gate.verify_held()

    def test_missing_status_while_held_fails_closed(self):
        self.paused_gate()
        self.gate.status_path.unlink()
        with self.assertRaisesRegex(RuntimeError, "Missing native pause acknowledgement"):
            self.gate.verify_held()


class FreshResumeCommandTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.patch = patch.object(pause, "time", self.clock)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.target = np.linspace(-.5, .5, 29)
        self.status = native_status(generation=2, paused=False, ticks=11,
                                    target=self.target.tolist(), resume_held=True)

    def test_discards_stale_and_almost_matching_dds_commands(self):
        stale = motor_command(self.target + .1)
        almost = motor_command(self.target)
        almost[5] += 1e-12
        self.assertTrue(np.allclose(almost[:145:5], self.target))
        exact = motor_command(self.target)
        exchange = Mock(side_effect=[stale, almost, exact])
        self.assertIs(pause.fresh_resume_command(self.status, exchange), exact)
        self.assertEqual(exchange.call_count, 3)

    def test_stale_dds_only_times_out(self):
        exchange = Mock(return_value=motor_command(self.target + .1))
        with self.assertRaisesRegex(RuntimeError, "DDS did not deliver"):
            pause.fresh_resume_command(self.status, exchange, timeout=.003)
        self.assertGreater(exchange.call_count, 1)

    def test_missing_wrong_size_or_nonfinite_audited_target_is_rejected(self):
        for target in (None, [0.] * 28, [float("nan")] * 29, [float("inf")] * 29):
            with self.subTest(target=repr(target)[:30]):
                exchange = Mock()
                with self.assertRaisesRegex(RuntimeError, "did not audit"):
                    pause.fresh_resume_command({"body_q_target": target}, exchange)
                exchange.assert_not_called()


class FakeGate:
    """Fake native boundary; the real Python transition logic is tested above."""
    def __init__(self, process, target):
        self.process = process
        self.target = target
        self.transitions = []
        self.resume_after_exchange = None
        self.resume_attempt_exchanges = []
        self.committed_generations = []
        self.held_checks = 0
        self.paused = False
        self.resume_held = False
        self.generation = 0
        self.ticks = 10
        self.history = 19
        self.status = None

    def transition(self, paused, pump):
        self.generation += 1
        self.transitions.append(paused)
        if not paused:
            self.resume_after_exchange = len(self.process.sent_states)
            self.resume_attempt_exchanges.append(self.resume_after_exchange)
            self.ticks += 1
            self.history += 1
        self.paused = paused
        self.resume_held = not paused
        self.status = native_status(generation=self.generation, paused=paused,
                                    ticks=self.ticks, history=self.history,
                                    target=self.target.tolist(), resume_held=self.resume_held)
        pump()
        return self.status.copy()

    def verify_held(self):
        if not self.paused:
            raise AssertionError("checked a gate that is not paused")
        self.held_checks += 1
        return self.status.copy()

    def commit_resume(self, status):
        if self.paused or not self.resume_held or status != self.status:
            raise AssertionError("commit must release the current held resume acknowledgement")
        self.committed_generations.append(status["generation"])
        self.resume_held = False
        return {"generation": status["generation"]}


class NativePosePauseTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.patches = [patch.object(pause, "time", self.clock), patch.object(demo, "time", self.clock)]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)
        self.process = object.__new__(demo.SonicProcess)
        self.process.wall_anchor = 40.0
        self.process.pose_pauses = []
        self.process.tracking_loss = "stop"
        self.process.teleop_status = np.array([0., 0., 1., 0., 0., 4.])
        self.process.input_selected = 1
        self.process.input_since = 98.0
        self.process.sent_states = []
        self.process.env = Mock()
        self.process.env.step.side_effect = AssertionError("physics must never step in pause callbacks")
        self.process.on_pose_pause = Mock()
        self.process.on_pose_resume = Mock()
        self.target = np.linspace(-.5, .5, 29)
        self.stale = motor_command(self.target + .1)
        self.exact = motor_command(self.target)
        self.gate = FakeGate(self.process, self.target)
        self.process.pause_control = self.gate
        self.state = np.arange(18, dtype=float)
        self.state[0] = 13.44
        self.original_state = self.state.copy()

    @staticmethod
    def sample(mode=4, age=0., selected=1, command=None):
        return dict(mode=mode, age=age, selected=selected, command=command)

    def install_exchange(self, samples):
        source = iter(samples)

        def exchange(state, pace=True):
            self.assertFalse(pace)
            self.assertFalse(np.shares_memory(state, self.state))
            np.testing.assert_array_equal(state, self.original_state)
            self.process.sent_states.append(state.copy())
            self.clock.advance()
            item = next(source)
            if isinstance(item, Exception):
                raise item
            # The unselected input is deliberately stale to exercise selection.
            status = np.array([5., 5., item["selected"], 0., 0., item["mode"]])
            status[0 if item["selected"] else 1] = item["age"]
            self.process.teleop_status = status
            return self.stale if item["command"] is None else item["command"]

        self.process._exchange_once = exchange

    def wait(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return self.process._wait_native_pose_pause(self.state)

    def assert_physics_unchanged(self):
        np.testing.assert_array_equal(self.state, self.original_state)
        self.process.env.step.assert_not_called()
        self.assertTrue(all(np.array_equal(x, self.original_state) for x in self.process.sent_states))

    def test_waits_for_post_resume_pose_then_exact_fresh_command(self):
        almost = self.exact.copy()
        almost[0] += 1e-12
        self.install_exchange([
            self.sample(),                          # Native pause acknowledgement pump.
            self.sample(),                          # Menu is still paused.
            self.sample(mode=2, age=.01),            # Mode resumed, but pose predates it.
            self.sample(mode=2, age=.09),            # Cached pose still within age threshold.
            self.sample(mode=2, age=.005),           # First pose received after resume edge.
            self.sample(mode=2),                    # Native resume acknowledgement pump.
            self.sample(mode=2, command=almost),    # Pipeline command is not exactly verified.
            self.sample(mode=2, command=self.exact),
            self.sample(mode=2, command=self.exact), # Raw DDS recheck after resume callback.
        ])
        started = self.clock.now
        command = self.wait()
        self.assertIs(command, self.exact)
        self.assertEqual(self.gate.transitions, [True, False])
        self.assertEqual(self.gate.committed_generations, [2])
        self.assertEqual(self.gate.resume_after_exchange, 5)
        self.assertEqual(self.gate.held_checks, 4)
        self.assertEqual(self.process.on_pose_pause.call_count, 8)
        self.process.on_pose_resume.assert_called_once_with()
        self.assertEqual(self.process.input_selected, 1)
        event, = self.process.pose_pauses
        self.assertTrue(event["resumed"])
        self.assertTrue(event["first_resumed_command_verified"])
        self.assertEqual(event["hold_sim_time_s"], 0.)
        self.assertAlmostEqual(event["wait_seconds"], self.clock.now - started)
        self.assertAlmostEqual(self.process.wall_anchor, 40. + event["wait_seconds"])
        self.assert_physics_unchanged()

    def test_menu_repause_resets_the_fresh_pose_requirement(self):
        self.install_exchange([
            self.sample(), self.sample(mode=2), self.sample(), self.sample(mode=2),
            self.sample(mode=2, age=.005), self.sample(mode=2),
            self.sample(mode=2, command=self.exact),
            self.sample(mode=2, command=self.exact),
        ])
        self.wait()
        self.assertEqual(self.gate.resume_after_exchange, 5)
        self.assert_physics_unchanged()

    def test_other_input_requires_its_own_fresh_pose_age(self):
        self.install_exchange([
            self.sample(), self.sample(mode=2, selected=0),
            self.sample(mode=2, selected=0, age=.12),
            self.sample(mode=2, selected=0, age=.005),
            self.sample(mode=2, selected=0),
            self.sample(mode=2, selected=0, command=self.exact),
            self.sample(mode=2, selected=0, command=self.exact),
        ])
        self.wait()
        self.assertEqual(self.gate.resume_after_exchange, 4)
        self.assertEqual(self.process.input_selected, 0)
        self.assert_physics_unchanged()

    def test_remote_stop_while_held_never_requests_resume_or_steps_physics(self):
        self.install_exchange([self.sample(), self.sample(), demo.TeleopStopped("remote stop")])
        started = self.clock.now
        with self.assertRaisesRegex(demo.TeleopStopped, "remote stop"):
            self.wait()
        self.assertEqual(self.gate.transitions, [True])
        self.assertEqual(self.gate.committed_generations, [])
        self.assertTrue(self.gate.paused)
        self.process.on_pose_resume.assert_not_called()
        event, = self.process.pose_pauses
        self.assertFalse(event["resumed"])
        self.assertAlmostEqual(self.process.wall_anchor, 40. + self.clock.now - started)
        self.assert_physics_unchanged()

    def test_callback_reset_while_held_never_requests_resume_or_steps_physics(self):
        self.install_exchange([self.sample(), self.sample()])
        self.process.on_pose_pause.side_effect = [None, None, demo.SceneReset()]
        with self.assertRaises(demo.SceneReset):
            self.wait()
        self.assertEqual(self.gate.transitions, [True])
        self.assertEqual(self.gate.committed_generations, [])
        self.assertTrue(self.gate.paused)
        self.process.on_pose_resume.assert_not_called()
        self.assertFalse(self.process.pose_pauses[0]["resumed"])
        self.assert_physics_unchanged()

    def test_lost_pause_manager_heartbeat_stops_without_unfreezing(self):
        self.install_exchange([self.sample(), self.sample(mode=-1)])
        with self.assertRaisesRegex(demo.TeleopStopped, "heartbeat lost"):
            self.wait()
        self.assertEqual(self.gate.transitions, [True])
        self.assertEqual(self.gate.committed_generations, [])
        self.assertTrue(self.gate.paused)
        self.process.on_pose_resume.assert_not_called()
        self.assert_physics_unchanged()

    def test_menu_repause_during_resume_ack_does_not_return_a_physics_command(self):
        # A repeated Menu edge must remain authoritative during the handshake.
        # A safe path either stops immediately or waits until the eventual stop;
        # it cannot return the verified command while mode still says paused.
        self.install_exchange([
            self.sample(), self.sample(mode=2), self.sample(mode=2, age=.005),
            self.sample(mode=4),
            self.sample(mode=4, command=self.exact),
            demo.TeleopStopped("stopped after re-pause"),
        ])
        with self.assertRaises(demo.TeleopStopped):
            self.wait()
        self.assertEqual(self.gate.transitions, [True, False, True])
        self.assertEqual(self.gate.committed_generations, [])
        self.assertTrue(self.gate.paused)
        self.process.on_pose_resume.assert_not_called()
        self.assertFalse(self.process.pose_pauses[0]["resumed"])
        self.assert_physics_unchanged()

    def test_heartbeat_lost_during_fresh_dds_wait_does_not_return_a_physics_command(self):
        self.install_exchange([
            self.sample(), self.sample(mode=2), self.sample(mode=2, age=.005),
            self.sample(mode=2),
            self.sample(mode=-1, command=self.exact),
            demo.TeleopStopped("stopped after heartbeat loss"),
        ])
        with self.assertRaises(demo.TeleopStopped):
            self.wait()
        self.assertEqual(self.gate.committed_generations, [])
        self.process.on_pose_resume.assert_not_called()
        self.assertFalse(self.process.pose_pauses[0]["resumed"])
        self.assert_physics_unchanged()

    def interrupted_resume_then_recover(self, interruption, during_dds=False, after_callback=False):
        selected = interruption["selected"]
        samples = [self.sample(), self.sample(mode=2), self.sample(mode=2, age=.005)]
        if during_dds or after_callback:
            samples.append(self.sample(mode=2))
        if after_callback:
            samples.append(self.sample(mode=2, command=self.exact))
        samples += [interruption,
                    self.sample(mode=4, selected=selected),  # New native pause ACK.
                    self.sample(mode=4, selected=selected),  # Remain paused.
                    self.sample(mode=2, selected=selected),  # A new resume edge.
                    self.sample(mode=2, selected=selected, age=.005),
                    self.sample(mode=2, selected=selected),  # Second held native output.
                    self.sample(mode=2, selected=selected, command=self.exact),
                    self.sample(mode=2, selected=selected, command=self.exact)]
        self.install_exchange(samples)
        command = self.wait()
        self.assertIs(command, self.exact)
        self.assertEqual(self.gate.transitions, [True, False, True, False])
        self.assertEqual(self.gate.committed_generations, [4])
        self.assertEqual(len(self.gate.resume_attempt_exchanges), 2)
        self.assertGreater(self.gate.resume_attempt_exchanges[1], self.gate.resume_attempt_exchanges[0] + 3)
        self.assertEqual(self.process.input_selected, selected)
        event, = self.process.pose_pauses
        self.assertEqual(event["interrupted_resumes"], 1)
        self.assertEqual(event["native_resume_ack"]["generation"], 4)
        self.assertTrue(event["resumed"])
        self.assertEqual(self.process.on_pose_resume.call_count, 2 if after_callback else 1)
        self.assert_physics_unchanged()

    def test_repause_during_resume_ack_recovers_with_new_input_and_commits_only_final_attempt(self):
        self.interrupted_resume_then_recover(self.sample(mode=4))

    def test_repause_during_dds_wait_recovers_and_commits_only_final_attempt(self):
        self.interrupted_resume_then_recover(self.sample(mode=4, command=self.exact), during_dds=True)

    def test_input_switch_during_resume_ack_requires_a_new_fresh_resume(self):
        self.interrupted_resume_then_recover(self.sample(mode=2, selected=0))

    def test_stale_input_during_dds_wait_repauses_before_accepting_exact_command(self):
        self.interrupted_resume_then_recover(self.sample(mode=2, age=.3, command=self.exact), during_dds=True)

    def test_heartbeat_wait_policy_repauses_and_recovers_during_resume_ack(self):
        self.process.tracking_loss = "wait"
        self.interrupted_resume_then_recover(self.sample(mode=-1))

    def test_repause_after_resume_callback_does_not_commit_interrupted_attempt(self):
        self.interrupted_resume_then_recover(self.sample(mode=4, command=self.exact), after_callback=True)

    def test_stale_input_after_resume_callback_does_not_commit_interrupted_attempt(self):
        self.interrupted_resume_then_recover(self.sample(mode=2, age=.3, command=self.exact), after_callback=True)

    def test_input_switch_after_resume_callback_does_not_commit_interrupted_attempt(self):
        self.interrupted_resume_then_recover(self.sample(mode=2, selected=0, command=self.exact), after_callback=True)

    def test_heartbeat_loss_after_resume_callback_stops_without_commit(self):
        self.install_exchange([
            self.sample(), self.sample(mode=2), self.sample(mode=2, age=.005),
            self.sample(mode=2), self.sample(mode=2, command=self.exact),
            self.sample(mode=-1, command=self.exact),
        ])
        with self.assertRaisesRegex(demo.TeleopStopped, "heartbeat lost"):
            self.wait()
        self.process.on_pose_resume.assert_called_once_with()
        self.assertEqual(self.gate.committed_generations, [])
        self.assertTrue(self.gate.resume_held)
        self.assert_physics_unchanged()

    def test_blocking_resume_callback_holds_native_and_drains_stale_pipeline_reply(self):
        self.process._dds_pending = True
        fresh_samples = [self.sample(), self.sample(mode=2), self.sample(mode=2, age=.005),
                         self.sample(mode=2), self.sample(mode=2, command=self.exact),
                         self.sample(mode=2, command=self.exact)]
        samples = []
        for fresh in fresh_samples:
            samples.extend([self.sample(mode=2, age=1.5, command=self.exact), fresh])
        self.install_exchange(samples)
        calls_before_callback = []

        def slow_callback():
            self.assertTrue(self.gate.resume_held)
            self.assertEqual(self.gate.committed_generations, [])
            calls_before_callback.append(self.process.on_pose_pause.call_count)
            self.clock.advance(.35)
            self.assertTrue(self.gate.resume_held)
            self.assert_physics_unchanged()

        self.process.on_pose_resume.side_effect = slow_callback
        self.assertIs(self.wait(), self.exact)
        self.assertEqual(self.gate.transitions, [True, False])
        self.assertEqual(self.gate.committed_generations, [2])
        self.assertEqual(len(self.process.sent_states), 12)
        self.assertEqual(calls_before_callback, [5])
        self.assertEqual(self.process.on_pose_pause.call_count, 5)
        self.assertNotIn("interrupted_resumes", self.process.pose_pauses[0])
        self.assertGreaterEqual(self.process.pose_pauses[0]["wait_seconds"], .35)
        self.assert_physics_unchanged()

    def test_resume_without_fresh_pose_times_out_while_native_and_physics_stay_paused(self):
        self.install_exchange([self.sample()] + [self.sample(mode=2, age=10.) for _ in range(30)])
        with self.assertRaisesRegex(demo.TeleopStopped, "tracking stream lost after Menu resume"):
            self.wait()
        self.assertEqual(self.gate.transitions, [True])
        self.assertTrue(self.gate.paused)
        self.assertEqual(self.gate.committed_generations, [])
        self.process.on_pose_resume.assert_not_called()
        self.assertGreater(self.process.pose_pauses[0]["wait_seconds"], 1.)
        self.assert_physics_unchanged()

    def test_explicit_menu_pause_allows_stale_input_until_remote_stop(self):
        self.install_exchange([self.sample(age=10.) for _ in range(30)] +
                              [demo.TeleopStopped("deliberate stop while menu remains paused")])
        with self.assertRaisesRegex(demo.TeleopStopped, "deliberate stop"):
            self.wait()
        self.assertEqual(self.gate.transitions, [True])
        self.assertTrue(self.gate.paused)
        self.assertEqual(self.gate.committed_generations, [])
        self.assertGreater(self.process.pose_pauses[0]["wait_seconds"], 1.)
        self.assert_physics_unchanged()

    def test_missing_strict_gate_fails_before_any_exchange_or_callback(self):
        self.process.pause_control = None
        self.process._exchange_once = Mock()
        with self.assertRaisesRegex(RuntimeError, "strict-pause backend is required"):
            self.wait()
        self.process._exchange_once.assert_not_called()
        self.process.on_pose_pause.assert_not_called()
        self.process.on_pose_resume.assert_not_called()
        self.assert_physics_unchanged()


if __name__ == "__main__":
    unittest.main()
