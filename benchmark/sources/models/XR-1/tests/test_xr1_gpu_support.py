"""Check GPU handoff ordering on tiny checkpoint fixtures without any GPUs."""

import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from h01_training import write_json
from xr1_gpu_support import Cancelled, wait_for_handoff


class SupportOrderingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="xr1-support-test-")
        self.root = Path(self.temp.name)
        self.donor, self.receiver = self.root / "donor", self.root / "receiver"
        self.donor.mkdir(); self.receiver.mkdir()
        write_json(self.donor / "run_status.json", {"status": "running"})
        write_json(self.receiver / "run_status.json", {"status": "running"})
        self.file = self.root / "request.json"
        write_json(self.file, {"job_dir": str(self.root), "cancelled": False,
                              "receiver_checkpoint_step": 70000,
                              "donor": {"output_dir": str(self.donor), "gpus": [0, 1, 2, 3]},
                              "receiver": {"output_dir": str(self.receiver), "gpus": [4, 5, 6, 7]}})
        self.stopped, self.phases = [], []

    def tearDown(self):
        self.temp.cleanup()

    def checkpoint(self, root, step):
        cp = root / f"checkpoint-{step}"
        model, optimizer = cp / "pretrained_model", cp / "pytorch_model"
        model.mkdir(parents=True); optimizer.mkdir()
        header = json.dumps({"x": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
        (model / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 4)
        for rank in range(4):
            (cp / f"random_states_{rank}.pkl").write_bytes(b"fixture")
            (optimizer / f"rank{rank}_optim_states.pt").write_bytes(b"fixture")
        (cp / "custom_checkpoint_0.pkl").write_bytes(b"fixture")
        write_json(cp / "progress.json", {"global_step": step})

    def stop(self, receiver):
        self.assertTrue((self.receiver / "checkpoint-70000/progress.json").is_file())
        self.stopped.append(receiver)
        write_json(self.receiver / "run_status.json", {"status": "stopped"})

    def emit(self, phase, **extra):
        self.phases.append(phase)

    def test_receiver_waits_at_saved_checkpoint_until_donor_completes(self):
        self.checkpoint(self.receiver, 70000)

        def advance(_):
            self.assertEqual(len(self.stopped), 1)
            self.assertEqual(self.phases[-1], "waiting_donor")
            self.checkpoint(self.donor, 80000)
            write_json(self.donor / "run_status.json", {"status": "completed"})

        wait_for_handoff(self.file, self.emit, self.stop, advance)
        self.assertEqual(len(self.stopped), 1)
        self.assertTrue((self.root / "receiver_handoff_validation.json").is_file())

    def test_donor_finishing_first_does_not_stop_receiver_before_checkpoint(self):
        self.checkpoint(self.donor, 80000)
        write_json(self.donor / "run_status.json", {"status": "completed"})

        def advance(_):
            self.assertFalse(self.stopped)
            self.assertEqual(self.phases[-1], "waiting_receiver_checkpoint")
            self.checkpoint(self.receiver, 70000)

        wait_for_handoff(self.file, self.emit, self.stop, advance)
        self.assertEqual(len(self.stopped), 1)

    def test_donor_stop_cancels_support_without_touching_receiver(self):
        write_json(self.donor / "run_status.json", {"status": "stopped"})
        with self.assertRaises(Cancelled):
            wait_for_handoff(self.file, self.emit, self.stop)
        self.assertFalse(self.stopped)

    def test_explicit_cancellation_never_starts_support(self):
        request = json.loads(self.file.read_text()); request["cancelled"] = True
        write_json(self.file, request)
        with self.assertRaises(Cancelled):
            wait_for_handoff(self.file, self.emit, self.stop)
        self.assertFalse(self.stopped)


if __name__ == "__main__":
    unittest.main()
