"""Compile and exercise the real pause handshake without loading robot policies."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
HARNESS = r'''
#include <cstdint>
#include <vector>
class StateLogger {
 public:
  struct Entry { uint64_t index; };
  std::vector<Entry> entries;
  size_t size() const { return entries.size(); }
  std::vector<Entry> GetLatest(size_t) const {
    return entries.empty() ? std::vector<Entry>{} : std::vector<Entry>{entries.back()};
  }
};
#include "sim_pause.hpp"
#include <iostream>
int main(int argc, char** argv) {
  try {
    SonicSimulationPause pause;
    StateLogger logger;
    pause.Load(argv[1]);
    std::string line;
    while (std::getline(std::cin, line)) {
      auto input = nlohmann::json::parse(line);
      if (input.at("op") == "poll") {
        std::cout << nlohmann::json({{"paused", pause.PollControl(&logger)}}) << std::endl;
      } else if (input.at("op") == "tick") {
        if (pause.PollControl(&logger)) throw std::runtime_error("blocked while paused");
        logger.entries.push_back({logger.entries.size()});
        std::array<double, 29> targets;
        targets.fill(input.value("target", 1.0));
        pause.ControlCompleted(&logger, targets);
        std::cout << "{}" << std::endl;
      } else if (input.at("op") == "planner") {
        auto lease = pause.PlannerLease();
        std::cout << nlohmann::json({{"blocked", pause.Paused()}}) << std::endl;
      }
    }
  } catch (const std::exception& error) {
    std::cout << nlohmann::json({{"error", error.what()}}) << std::endl;
    return 2;
  }
}
'''


class SimulationPauseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.build = tempfile.TemporaryDirectory(prefix='sonic-pause-test-build-')
        source = Path(cls.build.name)/'main.cpp'
        source.write_text(HARNESS)
        cls.executable = Path(cls.build.name)/'test_pause'
        subprocess.run(['c++', '-std=c++20', '-include', 'cstddef', '-I'+str(HERE),
                        str(source), '-pthread', '-o', str(cls.executable)], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.build.cleanup()

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix='sonic-pause-test-')
        self.path = Path(self.directory.name)
        self.process = None

    def tearDown(self):
        if self.process:
            self.process.stdin.close()
            self.process.wait(timeout=5)
            self.process.stdout.close()
        self.directory.cleanup()

    def start(self, interface='lo'):
        self.process = subprocess.Popen([str(self.executable), interface],
            env={**os.environ, 'G1_SIM_PAUSE_DIR': str(self.path)},
            text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def call(self, op, **values):
        self.process.stdin.write(json.dumps(dict(op=op, **values))+'\n')
        self.process.stdin.flush()
        return json.loads(self.process.stdout.readline())

    def request(self, generation, paused):
        temporary = self.path/'request.json.tmp'
        temporary.write_text(json.dumps(dict(generation=generation, paused=paused)))
        temporary.replace(self.path/'request.json')

    def release(self, generation):
        temporary = self.path/'release.json.tmp'
        temporary.write_text(json.dumps(dict(generation=generation)))
        temporary.replace(self.path/'release.json')

    def status(self):
        return json.loads((self.path/'status.json').read_text())

    def test_freeze_preserves_history_and_resume_reports_new_exact_target(self):
        self.request(0, False)
        self.start()
        self.call('tick', target=0.125)
        self.assertFalse(self.status()['resume_held'])
        self.call('tick', target=0.25)
        self.request(1, True)
        self.assertTrue(self.call('poll')['paused'])
        paused = self.status()
        self.assertEqual((paused['completed_control_ticks'], paused['history_index']), (2, 1))
        self.assertEqual(paused['body_q_target'], [0.25]*29)
        for _ in range(12):
            self.assertTrue(self.call('poll')['paused'])
            self.assertTrue(self.call('planner')['blocked'])
        self.assertEqual(self.status(), paused)
        self.request(2, False)
        self.assertFalse(self.call('poll')['paused'])
        resumed = self.status()
        self.assertEqual(resumed['completed_control_ticks'], 2)
        self.call('tick', target=-0.5)
        fresh = self.status()
        self.assertEqual((fresh['generation'], fresh['completed_control_ticks'], fresh['history_index']), (2, 3, 2))
        self.assertEqual(fresh['body_q_target'], [-0.5]*29)
        self.assertTrue(fresh['resume_held'])
        # Arbitrarily slow UI/DDS verification must not advance another tick.
        for _ in range(20):
            self.assertTrue(self.call('poll')['paused'])
            self.assertTrue(self.call('planner')['blocked'])
        self.assertEqual(self.status(), fresh)
        self.release(2)
        self.assertFalse(self.call('poll')['paused'])
        self.assertFalse(self.status()['resume_held'])
        self.call('tick', target=0.75)
        self.request(3, True)
        self.call('poll')
        self.assertEqual(self.status()['completed_control_ticks'], 4)

    def enter_resume_hold(self):
        self.request(1, True)
        self.start()
        self.call('poll')
        self.request(2, False)
        self.call('tick', target=0.25)
        self.assertTrue(self.status()['resume_held'])

    def test_stale_release_does_not_release_new_generation(self):
        self.enter_resume_hold()
        held = self.status()
        self.release(1)
        self.assertTrue(self.call('poll')['paused'])
        self.assertEqual(self.status(), held)

    def test_future_release_fails_closed(self):
        self.enter_resume_hold()
        self.release(3)
        self.assertIn('future', self.call('poll')['error'])
        self.assertTrue(self.status()['resume_held'])

    def test_malformed_release_fails_closed(self):
        self.enter_resume_hold()
        self.release('2')
        self.assertIn('integer generation', self.call('poll')['error'])
        self.assertTrue(self.status()['resume_held'])

    def test_repause_during_resume_hold_keeps_all_computation_blocked(self):
        self.enter_resume_hold()
        self.request(3, True)
        self.assertTrue(self.call('poll')['paused'])
        self.assertTrue(self.status()['paused'])
        self.assertFalse(self.status()['resume_held'])
        self.assertEqual(self.status()['completed_control_ticks'], 1)

    def test_reused_generation_fails_closed(self):
        self.request(1, True)
        self.start()
        self.call('poll')
        self.request(1, False)
        self.assertIn('reused', self.call('poll')['error'])
        self.assertTrue(self.status()['paused'])

    def test_malformed_request_fails_closed(self):
        self.request(0, False)
        self.start()
        self.call('poll')
        self.request('2', True)
        self.assertIn('integer generation', self.call('poll')['error'])

    def test_disappeared_request_fails_closed(self):
        self.request(1, True)
        self.start()
        self.call('poll')
        (self.path/'request.json').unlink()
        self.assertIn('disappeared', self.call('poll')['error'])

    def test_hardware_interface_rejects_opt_in(self):
        self.start('eth0')
        self.assertIn('loopback lo', json.loads(self.process.stdout.readline())['error'])
        self.assertFalse((self.path/'status.json').exists())


if __name__ == '__main__':
    unittest.main()
