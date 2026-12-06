"""Exercise office process management using sleeping Python workers, never GPUs."""

import contextlib
import io
import json
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import office_training as office
import office_extension as extension


FIXTURE = r'''
import json, os, signal, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[2])
import office_training as office
mode = sys.argv[1]
if mode == "controller":
    office.OFFICE_OUTPUT = Path(sys.argv[3])
    manifest = Path(sys.argv[4])
    def check(group, *args):
        if "fail-check" in sys.argv:
            raise RuntimeError("fixture preflight failure")
        if "slow-check" in sys.argv:
            time.sleep(30)
        return {"status": "passed"}
    office.run_check = check
    office.resources_ready = lambda *args: None
    def command(group):
        return [sys.executable, "-B", __file__, "training", sys.argv[2],
                group["output_dir"], "fail" if "fail-first" in sys.argv and group["id"] == "o01-o08" else "sleep"]
    office.training_command = command
    raise SystemExit(office.worker(manifest))
elif mode == "extension-controller":
    office.OFFICE_OUTPUT = Path(sys.argv[3])
    office.resources_ready = lambda *args: None
    import office_extension as extension
    extension.resume_command = lambda group: [sys.executable, "-B", __file__, "resumed-training",
                                               sys.argv[2], group["output_dir"], str(group["steps"])]
    raise SystemExit(extension.worker(Path(sys.argv[4])))
elif mode == "sleep-worker":
    while True:
        time.sleep(10)
elif mode == "ignore":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    Path(sys.argv[3]).write_text("ready")
    while True:
        time.sleep(10)
elif mode == "orphan-leader":
    ready = Path(sys.argv[3])
    child = subprocess.Popen([sys.executable, "-B", __file__, "ignore", sys.argv[2], str(ready)])
    ready.with_suffix(".pid").write_text(str(child.pid))
    while True:
        time.sleep(10)
elif mode in ("training", "resumed-training"):
    run = Path(sys.argv[3]); run.mkdir(parents=True, exist_ok=True)
    resumed = mode == "resumed-training"
    total, initial = (int(sys.argv[4]), 10000) if resumed else (40000, 0)
    office.write_json(run/"launch_plan.json", {"steps": total, "save_steps": 10000})
    if not resumed and sys.argv[4] == "fail":
        office.write_json(run/"run_status.json", {"status": "failed", "initial_step": 0})
        raise SystemExit(1)
    child = subprocess.Popen([sys.executable, "-B", __file__, "sleep-worker", sys.argv[2],
                              str(run/"launch_plan.json")], start_new_session=True)
    def stop(*args):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    office.write_json(run/"run_status.json", {"status": "running", "initial_step": initial,
                      "launcher_pid": os.getpid(), "torchrun_pid": child.pid})
    if resumed:
        office.write_json(run/"resume_state.json", {"checkpoint_step": initial, "optimizer_and_rng_restored": True})
    with (run/"train.log").open("a" if resumed else "w") as stream:
        stream.write(json.dumps({"step": initial+100, "loss": 0.3, "elapsed_training_seconds": 10})+"\n"+
                     json.dumps({"step": initial+120, "loss": 0.2, "elapsed_training_seconds": 12})+"\n")
    try:
        child.wait()
    except KeyboardInterrupt:
        try: os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError: pass
        child.wait(timeout=5)
        office.write_json(run/"run_status.json", {"status": "stopped", "initial_step": 0,
                          "launcher_pid": os.getpid(), "torchrun_pid": child.pid})
        raise SystemExit(130)
'''


class TtyBuffer(io.StringIO):
    def isatty(self):
        return True


class OfficeProcessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="xr1-office-test-")
        self.root = Path(self.temp.name)
        self.patch = patch.object(office, "OFFICE_OUTPUT", self.root / "office")
        self.patch.start()
        self.fixture = self.root / "fixture.py"
        self.fixture.write_text(FIXTURE)
        self.controllers = []
        self.manifests = []
        self.extra = []

    def tearDown(self):
        for manifest in self.manifests:
            try:
                office.stop(manifest, "both")
            except (OSError, RuntimeError, ValueError):
                pass
        for child in self.controllers + self.extra:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=5)
        self.patch.stop()
        self.temp.cleanup()

    def launch(self, *options, steps=office.DEFAULT_STEPS):
        real_popen = subprocess.Popen

        def fixture_popen(command, **kwargs):
            self.assertIn("--worker", command)
            command = [sys.executable, "-B", str(self.fixture), "controller", str(office.ROOT),
                       str(office.OFFICE_OUTPUT), command[-1], *options]
            process = real_popen(command, **kwargs)
            self.controllers.append(process)
            return process

        with patch.object(office.subprocess, "Popen", side_effect=fixture_popen):
            manifest = office.launch("both", steps)
        self.manifests.append(manifest)
        return manifest

    def wait_for(self, predicate, timeout=10):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.05)
        self.fail("Fixture did not reach the expected state")

    def test_partial_stop_nested_workers_progress_and_unrelated_process(self):
        outsider = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
        self.extra.append(outsider)
        manifest = self.launch()
        self.wait_for(lambda: all(row["step"] == 120 for row in office.snapshots(manifest, "both")))
        rows = office.snapshots(manifest, "both")
        self.assertEqual([row["gpus"] for row in rows], [[0, 1, 2, 3], [4, 5, 6, 7]])
        self.assertTrue(all(row["total"] == office.DEFAULT_STEPS and "loss=0.2000" in row["detail"] for row in rows))
        with contextlib.redirect_stdout(io.StringIO()) as output, contextlib.redirect_stderr(io.StringIO()):
            office.watch(manifest, "both")
        self.assertIn("O01_O08", output.getvalue())
        self.assertIn("O09_O10", output.getvalue())
        before = office.load_manifest(manifest)
        first, second = before["groups"]
        first_targets = office.training_processes(first)
        second_targets = office.training_processes(second)
        office.stop(manifest, "o01-o08")
        self.assertTrue(all(not office.alive(identity) for identity in first_targets))
        self.assertTrue(all(office.alive(identity) for identity in second_targets))
        self.assertIsNone(outsider.poll())
        office.stop(manifest, "both")
        self.controllers[0].wait(timeout=5)
        self.assertTrue(all(not office.alive(identity) for identity in second_targets))
        self.assertIsNone(outsider.poll())
        tty = TtyBuffer()
        with contextlib.redirect_stderr(tty):
            office.watch(manifest, "both")
        self.assertIn("O01_O08 GPU 0-3", tty.getvalue())
        self.assertIn("O09_O10 GPU 4-7", tty.getvalue())
        self.assertIn(f"120/{office.DEFAULT_STEPS}", tty.getvalue())

    def test_preflight_failure_starts_no_training(self):
        manifest = self.launch("fail-check")
        self.controllers[0].wait(timeout=10)
        result = office.load_manifest(manifest)
        self.assertEqual(result["status"], "failed")
        self.assertIn("fixture preflight failure", result["error"])
        self.assertTrue(all("launcher" not in group for group in result["groups"]))

    def test_stop_during_preflight_prevents_later_launch(self):
        manifest = self.launch("slow-check")
        self.wait_for(lambda: office.load_manifest(manifest)["status"] == "checking")
        office.stop(manifest, "both")
        self.controllers[0].wait(timeout=5)
        result = office.load_manifest(manifest)
        self.assertEqual(result["status"], "stopped")
        self.assertTrue(all("launcher" not in group for group in result["groups"]))

    def test_one_failed_group_leaves_other_running(self):
        manifest = self.launch("fail-first")
        self.wait_for(lambda: office.load_manifest(manifest)["groups"][0]["status"] == "failed")
        result = office.load_manifest(manifest)
        self.assertTrue(office.alive(result["groups"][1]["launcher"]))
        self.assertIsNone(self.controllers[0].poll())

    def test_pid_reuse_guard_and_forced_stop(self):
        ready = self.root / "ready"
        process = subprocess.Popen([sys.executable, "-B", str(self.fixture), "ignore", str(office.ROOT), str(ready)], start_new_session=True)
        self.extra.append(process)
        self.wait_for(ready.exists)
        identity = office.process_info(process.pid)
        group = office.make_groups("o01-o08", "force-stop")[0]
        group["launcher"] = {**identity, "start_ticks": identity["start_ticks"] + 1}
        office.stop_group(group, timeout=0.1)
        self.assertIsNone(process.poll())
        group["launcher"] = identity
        office.stop_group(group, timeout=0.2)
        self.assertEqual(process.wait(timeout=5), -signal.SIGKILL)

    def test_reject_apartment_manifest(self):
        apartment = self.root / "apartment" / "run_manifest.json"
        apartment.parent.mkdir()
        apartment.write_text("{}")
        with self.assertRaisesRegex(ValueError, "office run manifest"):
            office.load_manifest(apartment)

    def test_stop_cleans_workers_after_group_leader_exits(self):
        ready = self.root / "orphan-ready"
        leader = subprocess.Popen([sys.executable, "-B", str(self.fixture), "orphan-leader",
                                   str(office.ROOT), str(ready)], start_new_session=True)
        self.extra.append(leader)
        self.wait_for(ready.exists)
        identity = office.process_info(leader.pid)
        worker_pid = int(ready.with_suffix(".pid").read_text())
        worker_identity = office.process_info(worker_pid)
        group = office.make_groups("o01-o08", "orphan-stop")[0]
        group["launcher"] = identity
        try:
            office.stop_group(group, timeout=0.2)
            leader.wait(timeout=5)
            self.assertFalse(office.target_alive(identity))
            self.assertFalse(office.alive(worker_identity))
        finally:
            if office.alive(worker_identity):
                os.kill(worker_pid, signal.SIGKILL)

    def extend(self, manifest):
        real_popen = subprocess.Popen

        def fixture_popen(command, **kwargs):
            self.assertIn("--worker", command)
            command = [sys.executable, "-B", str(self.fixture), "extension-controller", str(office.ROOT),
                       str(office.OFFICE_OUTPUT), command[-1]]
            process = real_popen(command, **kwargs)
            self.controllers.append(process)
            return process

        with patch.object(extension.subprocess, "Popen", side_effect=fixture_popen):
            extension.request_extension(manifest, 80000)

    def complete_checkpoint(self, group):
        checkpoint = Path(group["output_dir"]) / "checkpoint-10000"
        export = checkpoint / "pretrained_model"
        export.mkdir(parents=True)
        header = json.dumps({"tensor": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
        (export / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<f", 1.0))
        optimizer = checkpoint / "pytorch_model"
        optimizer.mkdir()
        for rank in range(4):
            (checkpoint / f"random_states_{rank}.pkl").write_bytes(b"fixture")
            (optimizer / f"rank_{rank}_optim_states.pt").write_bytes(b"fixture")
        (checkpoint / "custom_checkpoint_0.pkl").write_bytes(b"fixture")
        office.write_json(checkpoint / "progress.json", {"global_step": 10000})

    def test_extension_keeps_trainers_alive_then_resumes_at_complete_checkpoint(self):
        manifest = self.launch(steps=40000)
        self.wait_for(lambda: all(row["step"] == 120 for row in office.snapshots(manifest, "both")))
        before = office.load_manifest(manifest)
        original = [group["launcher"] for group in before["groups"]]
        self.extend(manifest)
        self.controllers[0].wait(timeout=5)
        self.assertEqual(self.controllers[0].returncode, -signal.SIGKILL)
        self.assertTrue(all(office.alive(identity) for identity in original))
        pending = office.load_manifest(manifest)
        self.assertTrue(all(group["steps"] == 80000 for group in pending["groups"]))
        self.assertTrue(all(group["extension"]["checkpoint_step"] == 10000 for group in pending["groups"]))
        for group in pending["groups"]:
            command = extension.resume_command(group)
            self.assertIn("--resume", command)
            self.assertNotIn("--output-dir", command)
            self.assertEqual(command[command.index("--steps") + 1], "80000")
        # A directory without the final progress marker must not trigger a stop.
        first = Path(pending["groups"][0]["output_dir"]) / "checkpoint-10000"
        first.mkdir()
        time.sleep(0.3)
        self.assertTrue(all(office.alive(identity) for identity in original))
        for group in pending["groups"]:
            self.complete_checkpoint(group)
        self.wait_for(lambda: all(group["extension"]["phase"] == "active" for group in office.load_manifest(manifest)["groups"]))
        after = office.load_manifest(manifest)
        self.assertTrue(all(not office.alive(identity) for identity in original))
        self.assertTrue(all(office.alive(group["launcher"]) for group in after["groups"]))
        self.assertTrue(all(row["step"] == 10120 and row["total"] == 80000 and "save=1/8" in row["detail"]
                            for row in office.snapshots(manifest, "both")))

    def test_stop_cancels_pending_extension(self):
        manifest = self.launch(steps=40000)
        self.wait_for(lambda: all(row["step"] == 120 for row in office.snapshots(manifest, "both")))
        self.extend(manifest)
        office.stop(manifest, "both")
        self.controllers[-1].wait(timeout=5)
        result = office.load_manifest(manifest)
        self.assertEqual(result["status"], "stopped")
        self.assertTrue(all(group["extension"]["phase"] == "cancelled" for group in result["groups"]))
        self.assertTrue(all(not office.alive(group["launcher"]) for group in result["groups"]))


if __name__ == "__main__":
    unittest.main()
