"""Give all eight GPUs to H09/H10 after H01/H08 finishes its 80000 steps."""

import argparse
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from h01_training import PROJECT, ROOT, event_time, resources_ready, validate_training_checkpoints, write_json
from office_training import alive, process_info, stop_group, target_alive, training_processes
from xr1_split_training import cpu_environment, training_rows

ACTIVE_PHASES = {"waiting_receiver_checkpoint", "waiting_donor", "resharding", "waiting_resources",
                 "starting_eight_gpu", "verifying_eight_gpu"}


class Cancelled(RuntimeError):
    pass


def read_json(path):
    return json.loads(Path(path).read_text())


def proof(run, step, gpus):
    report = validate_training_checkpoints(Path(run), step - 1, {
        "steps": step, "save_steps": 10000, "gpus": gpus,
    })
    scheduler = Path(run) / f"checkpoint-{step}/custom_checkpoint_0.pkl"
    if not scheduler.is_file() or scheduler.stat().st_size == 0:
        raise ValueError(f"No scheduler state in {scheduler.parent}")
    return report


def source_identity(group):
    status = read_json(Path(group["output_dir"]) / "run_status.json")
    result = copy.deepcopy(group)
    result["launcher"] = process_info(status["launcher_pid"])
    result["torchrun"] = process_info(status["torchrun_pid"])
    if not alive(result["launcher"]):
        raise RuntimeError(f"{group['name']} is not running")
    return result


def wait_for_handoff(request_file, status, stop_receiver=None, sleep=None):
    stop_receiver = stop_receiver or stop_group
    sleep = sleep or time.sleep
    request = read_json(request_file)
    donor, receiver = request["donor"], request["receiver"]
    step = request["receiver_checkpoint_step"]
    paused, donor_done = False, False
    while not (paused and donor_done):
        if read_json(request_file).get("cancelled"):
            raise Cancelled("GPU support was cancelled")
        donor_status = read_json(Path(donor["output_dir"]) / "run_status.json")
        if donor_status["status"] in {"failed", "stopped"}:
            raise Cancelled("H01-H08 stopped before its normal 80000-step completion")
        if donor_status["status"] == "completed" and not donor_done:
            proof(donor["output_dir"], 80000, donor["gpus"])
            donor_done = True
        receiver_status = read_json(Path(receiver["output_dir"]) / "run_status.json")
        if not paused:
            checkpoint = Path(receiver["output_dir"]) / f"checkpoint-{step}/progress.json"
            if checkpoint.is_file():
                validation = proof(receiver["output_dir"], step, receiver["gpus"])
                write_json(Path(request["job_dir"]) / "receiver_handoff_validation.json", validation)
                stop_receiver(receiver)
                write_json(Path(receiver["output_dir"]) / "gpu_support_pause.json", {
                    "time": event_time(), "checkpoint_step": step, "reason": "resume_on_eight_gpus",
                })
                paused = True
            elif receiver_status["status"] in {"failed", "stopped"}:
                raise Cancelled("H09-H10 stopped before its GPU support checkpoint")
            elif receiver_status["status"] == "completed":
                raise Cancelled("H09-H10 already completed; additional GPUs are not needed")
        if not (paused and donor_done):
            status("waiting_donor" if paused else "waiting_receiver_checkpoint")
            sleep(0.2)
    return request


def eight_gpu_command(request):
    return ["bash", str(ROOT / "train_h01.sh"), "--dataset", "h09-h10",
            "--gpus", "0,1,2,3,4,5,6,7", "--master-port", "29672",
            "--global-batch-size", "64", "--per-gpu-batch-size", "8", "--steps", "80000",
            "--resume-from-checkpoint", request["converted_checkpoint"], "--output-dir", request["output_dir"]]


def schedule(main_request_file):
    main_request_file = Path(main_request_file).resolve()
    request = read_json(main_request_file)
    groups = request["groups"]
    if [g["dataset"] for g in groups] != ["h01-h08", "h09-h10"] or [g["gpus"] for g in groups] != [[0, 1, 2, 3], [4, 5, 6, 7]]:
        raise ValueError("Expected the active apartment four-plus-four GPU run")
    job = Path(request["job_dir"])
    support_file = job / "gpu_support_request.json"
    if support_file.exists():
        old = read_json(support_file)
        if alive(old.get("controller")) and not old.get("cancelled"):
            return support_file
    donor, receiver = [source_identity(g) for g in groups]
    rows = training_rows(Path(receiver["output_dir"]) / "train.log")
    if rows and rows[-1]["step"] >= 70000:
        raise ValueError("The receiver passed 70000; choose a new complete-checkpoint handoff")
    label = event_time().replace(":", "").replace("+0800", "").replace("T", "_")
    root = PROJECT / "alt/XR-1/H09_H10"
    support = {"ready": True, "created_at": event_time(), "cancelled": False,
               "main_request_file": str(main_request_file), "job_dir": str(job),
               "donor": donor, "receiver": receiver, "receiver_checkpoint_step": 70000,
               "converted_checkpoint": str(root / f"resharded8_support_{label}" / "checkpoint-70000"),
               "output_dir": str(root / f"train80k_8gpu_support_from70000_batch64_{label}")}
    write_json(support_file, support)
    write_json(job / "gpu_support_status.json", {"status": "waiting_receiver_checkpoint", "time": event_time()})
    with (job / "gpu_support.log").open("ab", buffering=0) as stream:
        child = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), "--worker", str(support_file)],
                                 cwd=PROJECT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                 start_new_session=True, close_fds=True)
    support["controller"] = process_info(child.pid)
    write_json(support_file, support)
    pointer = {"request_file": str(support_file), "controller": support["controller"], "status": "scheduled"}
    request["gpu_support"] = pointer
    write_json(main_request_file, request)
    for name in ("latest_apartment_training.json", "latest_split_training.json"):
        path = ROOT / name
        meta = read_json(path)
        meta["gpu_support"] = pointer
        write_json(path, meta)
    write_json(ROOT / "latest_gpu_support.json", pointer)
    return support_file


def worker(request_file):
    request_file = Path(request_file).resolve()
    request = read_json(request_file)
    job = Path(request["job_dir"])
    last_phase = None

    def status(phase, **extra):
        nonlocal last_phase
        report = {"status": phase, "time": event_time(), "controller_pid": os.getpid(), **extra}
        write_json(job / "gpu_support_status.json", report)
        if phase != last_phase or extra:
            print(json.dumps(report), flush=True)
        last_phase = phase

    def interrupted(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    try:
        if not request.get("ready"):
            raise ValueError("GPU support configuration is not ready")
        request = wait_for_handoff(request_file, status)
        if read_json(request_file).get("cancelled"):
            raise Cancelled("GPU support was cancelled")
        checkpoint = str(Path(request["receiver"]["output_dir"]) / "checkpoint-70000")
        status("resharding", checkpoint=checkpoint)
        command = [str(ROOT / ".venv/bin/python"), "-B", str(ROOT / "xr1_reshard_checkpoint.py"),
                   checkpoint, request["converted_checkpoint"], "--world-size", "8"]
        with (job / "reshard_receiver_to8.log").open("ab", buffering=0) as stream:
            subprocess.run(command, cwd=PROJECT, env=cpu_environment(), stdout=stream,
                           stderr=subprocess.STDOUT, check=True)
        converted = read_json(Path(request["converted_checkpoint"]) / "resharding.json")
        if (converted["status"] != "passed" or converted["checkpoint_step"] != 70000
                or converted["target_world_size"] != 8 or not converted["model_parameters_equal_source"]):
            raise ValueError("The eight-GPU checkpoint did not pass conversion validation")
        status("waiting_resources")
        deadline = time.monotonic() + 120
        while True:
            if read_json(request_file).get("cancelled"):
                raise Cancelled("GPU support was cancelled")
            try:
                resources_ready(range(8), 29672)
                break
            except (RuntimeError, OSError):
                if time.monotonic() >= deadline:
                    raise
                time.sleep(1)
        status("starting_eight_gpu")
        command = eight_gpu_command(request)
        with (job / "H09_H10.eight_gpu.launcher.log").open("ab", buffering=0) as stream:
            child = subprocess.Popen(command, cwd=PROJECT, stdin=subprocess.DEVNULL, stdout=stream,
                                     stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
        main_file = Path(request["main_request_file"])
        main = read_json(main_file)
        receiver = main["groups"][1]
        receiver.setdefault("previous_stages", []).append(copy.deepcopy(receiver))
        receiver.update(gpus=list(range(8)), initial_step=70000, per_gpu_batch_size=8,
                        source_checkpoint=checkpoint, resume_checkpoint=request["converted_checkpoint"],
                        output_dir=request["output_dir"], launcher_pid=child.pid, command=command,
                        launcher_log=str(job / "H09_H10.eight_gpu.launcher.log"))
        write_json(main_file, main)
        for name in ("latest_apartment_training.json", "latest_split_training.json"):
            meta = read_json(ROOT / name)
            meta["groups"] = main["groups"]
            write_json(ROOT / name, meta)
        status("verifying_eight_gpu", launcher_pid=child.pid)
        run = Path(request["output_dir"])
        while True:
            if read_json(request_file).get("cancelled"):
                raise Cancelled("GPU support was cancelled")
            state_file = run / "run_status.json"
            state = read_json(state_file) if state_file.exists() else {}
            if state.get("status") in {"failed", "stopped"} or child.poll() is not None:
                raise RuntimeError(f"Eight-GPU continuation exited; see {run / 'train.log'}")
            rows = training_rows(run / "train.log")
            if rows and rows[-1]["step"] >= 70020:
                resume = read_json(run / "resume_state.json")
                weights = read_json(run / "weight_loading.json")
                plan = read_json(run / "launch_plan.json")
                if (resume["checkpoint_step"] != 70000 or not resume["optimizer_and_rng_restored"]
                        or weights["total_parameters"] != weights["trainable_parameters"]
                        or plan["gpus"] != list(range(8)) or plan["effective_batch_size"] != 64
                        or plan["data"]["episodes"] != 100 or plan["data"]["frames"] != 507903):
                    raise ValueError("Eight-GPU continuation failed its restoration checks")
                status("eight_gpu_running", step=rows[-1]["step"], output_dir=str(run))
                break
            time.sleep(2)
    except (Cancelled, KeyboardInterrupt) as error:
        status("cancelled", reason=str(error))
        return 0
    except Exception as error:
        status("failed", error=str(error))
        raise
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--schedule", nargs="?", const="", metavar="TRAINING_REQUEST")
    modes.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    modes.add_argument("--cancel", action="store_true")
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker)
    if args.cancel:
        pointer = read_json(ROOT / "latest_gpu_support.json")
        request = read_json(pointer["request_file"])
        request["cancelled"] = True
        write_json(pointer["request_file"], request)
        if alive(request.get("controller")):
            os.kill(request["controller"]["pid"], signal.SIGTERM)
        print("Automatic GPU support cancelled")
        return 0
    request = Path(args.schedule) if args.schedule else Path(read_json(ROOT / "latest_apartment_training.json")["request_file"])
    print(f"Scheduled GPU support: {schedule(request)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
