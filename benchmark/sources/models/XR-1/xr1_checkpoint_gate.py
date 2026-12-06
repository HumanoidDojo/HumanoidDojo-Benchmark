"""Stop a known training process after a complete checkpoint, then hand off."""

import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time

from h01_training import event_time, write_json


def process_state(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return fields[0], int(fields[19])
    except (OSError, IndexError, ValueError):
        return None


def process_alive(pid, start_ticks):
    state = process_state(pid)
    return state is not None and state[0] != "Z" and state[1] == start_ticks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    args = parser.parse_args()
    request_file = args.request.resolve()
    request = json.loads(request_file.read_text())
    job = request_file.parent
    source = Path(request["source_run"])
    target = request["handoff_step"]
    checkpoint = source / f"checkpoint-{target}"

    def status(state, **extra):
        report = {"status": state, "time": event_time(), "controller_pid": os.getpid(),
                  "source_run": str(source), "handoff_step": target, **extra}
        write_json(job / "handoff_status.json", report)
        print(json.dumps(report), flush=True)

    try:
        status("waiting_for_checkpoint")
        while not (checkpoint / "progress.json").is_file():
            if not process_alive(request["source_launcher_pid"], request["source_launcher_start_ticks"]):
                raise RuntimeError("Source training exited before the requested checkpoint was saved")
            time.sleep(0.1)
        progress = json.loads((checkpoint / "progress.json").read_text())
        if progress["global_step"] != target:
            raise ValueError("Checkpoint progress does not match the requested handoff step")
        if not process_alive(request["source_launcher_pid"], request["source_launcher_start_ticks"]):
            raise RuntimeError("Source launcher changed before handoff")
        if os.getpgid(request["source_torchrun_pid"]) != request["source_torchrun_pid"]:
            raise RuntimeError("Source torchrun no longer owns the expected process group")
        os.kill(request["source_launcher_pid"], signal.SIGTERM)
        status("stopping_after_checkpoint", checkpoint=str(checkpoint))
        deadline = time.monotonic() + 45
        while (process_alive(request["source_torchrun_pid"], request["source_torchrun_start_ticks"])
               or process_alive(request["source_launcher_pid"], request["source_launcher_start_ticks"])):
            if time.monotonic() > deadline:
                if process_alive(request["source_torchrun_pid"], request["source_torchrun_start_ticks"]):
                    os.killpg(request["source_torchrun_pid"], signal.SIGKILL)
                raise RuntimeError("Source process group needed forced termination; checkpoint preserved")
            time.sleep(0.2)
        write_json(source / "gpu_split_stop.json", {
            "reason": "user_requested_four_plus_four_gpu_training", "checkpoint_step": target,
            "checkpoint": str(checkpoint), "time": event_time(), "handoff_job": str(job),
        })
        status("waiting_for_prepared_configuration", checkpoint=str(checkpoint))
        while True:
            request = json.loads(request_file.read_text())
            if request.get("ready"):
                break
            time.sleep(1)
        script = Path(__file__).with_name("xr1_split_training.py")
        os.execv(sys.executable, [sys.executable, "-B", str(script), "--execute", str(request_file)])
    except Exception as error:
        status("failed", error=str(error))
        raise


if __name__ == "__main__":
    main()
