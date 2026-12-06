"""Fine-tune the 40k XR-1 checkpoint on successful native-clock H02/H07 rollouts."""

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys

from h01_data import H01Dataset
from h01_training import ROOT, event_time, write_json
from xr1_progress import show_progress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    trial, checkpoint = args.trial.resolve(), args.checkpoint.resolve()
    output = trial / "training"
    if output.exists():
        raise FileExistsError(output)
    roots = tuple(next((trial / "datasets").glob(task + "_*")) for task in ("H02", "H07"))
    original = json.loads((checkpoint.parent / "data_features.json").read_text())
    dataset = H01Dataset(roots)
    metadata = dataset.metadata()
    dimensions = ("state_dim", "action_dim", "state_order", "action_order", "action_dimensions", "action_horizon")
    if any(metadata[key] != original[key] for key in dimensions):
        raise ValueError("Trial feature layout differs from the starting checkpoint")
    metadata["normalization"] = original["normalization"]
    raw = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,memory.total,memory.used", "--format=csv,noheader,nounits"
    ], text=True)
    memory = {int(i): int(total)-int(used) for i, total, used in
              (line.split(",") for line in raw.splitlines())}
    if any(memory.get(gpu, 0) < 40000 for gpu in range(8)):
        raise RuntimeError("The eight-GPU trial needs at least 40,000 MiB free per GPU")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 29671))
    output.mkdir()
    config = {
        "model": "XR-1", "stage": "stage3", "full_finetune": True,
        "freeze_vision_encoder": False, "freeze_language_encoder": False,
        "train_expert_only": False, "train_state_proj": True, "stage1_supervised": False,
        "gpus": list(range(8)), "steps": 1000, "smoke_steps": 0, "save_steps": 1000,
        "per_gpu_batch_size": 8, "gradient_accumulation_steps": 1, "effective_batch_size": 64,
        "data_workers": 2, "bf16": True, "deepspeed_zero_stage": 2, "learning_rate": 1e-5,
        "initial_checkpoint": str(checkpoint), "resume_checkpoint": None,
        "preserve_normalization": True, "data": metadata, "output_dir": str(output),
    }
    command = [
        sys.executable, "-B", "-m", "torch.distributed.run", "--nnodes=1", "--nproc_per_node=8",
        "--master_addr=127.0.0.1", "--master_port=29671", str(ROOT / "h01_training.py"),
        "--worker-config", str(output / "launch_plan.json"),
    ]
    config["command"] = command
    write_json(output / "launch_plan.json", config)
    status = {
        "status": "starting", "output_dir": str(output), "launcher_pid": os.getpid(),
        "hostname": socket.gethostname(), "started_at": event_time(), "initial_step": 0,
    }
    write_json(output / "run_status.json", status)
    child = None
    code = 1
    try:
        with (output / "train.log").open("w") as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                     cwd=ROOT / "source",
                                     env=dict(os.environ, CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"),
                                     start_new_session=True)
            status.update(status="running", torchrun_pid=child.pid, log_offset=0)
            write_json(output / "run_status.json", status)
            print(f"Training log {output / 'train.log'}", flush=True)
            if sys.stderr.isatty():
                show_progress(output, child=child)
            code = child.wait()
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        status.update(status="completed" if code == 0 else "failed", exit_code=code, ended_at=event_time())
        write_json(output / "run_status.json", status)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
