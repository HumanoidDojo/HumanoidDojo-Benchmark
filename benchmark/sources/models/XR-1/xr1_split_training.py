"""Perform and watch the requested 50k eight-GPU to four-plus-four handoff."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from h01_training import ROOT, PROJECT, event_time, resources_ready, validate_training_checkpoints, write_json


def cpu_environment():
    env = os.environ.copy()
    runtime = PROJECT / "deps/a800_n1.7_20261105/ffmpeg6"
    for key, value in (("LD_PRELOAD", runtime / "lib/libstdc++.so.6"),
                       ("LD_LIBRARY_PATH", runtime / "lib")):
        env[key] = str(value) + (":" + env[key] if env.get(key) else "")
    env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    return env


def training_command(group):
    return ["bash", str(ROOT / "train_h01.sh"), "--dataset", group["dataset"],
            "--gpus", ",".join(map(str, group["gpus"])),
            "--master-port", str(group["master_port"]),
            "--global-batch-size", str(group["effective_batch_size"]),
            "--per-gpu-batch-size", str(group["per_gpu_batch_size"]),
            "--steps", str(group["steps"]), "--resume-from-checkpoint", group["resume_checkpoint"],
            "--output-dir", group["output_dir"]]


def request_path(value):
    if value:
        return Path(value).resolve()
    return Path(json.loads((ROOT / "latest_split_training.json").read_text())["request_file"])


def validate_request(request):
    groups = request["groups"]
    if len(groups) != 2 or [g["dataset"] for g in groups] != ["h01-h08", "h09-h10"]:
        raise ValueError("Expected H01-H08 and H09-H10 training groups")
    if groups[0]["gpus"] != [0, 1, 2, 3] or groups[1]["gpus"] != [4, 5, 6, 7]:
        raise ValueError("Expected disjoint four-GPU groups on this host")
    if len({g["master_port"] for g in groups}) != 2:
        raise ValueError("Training groups need separate distributed ports")
    for group in groups:
        if group["steps"] != 80000 or group["effective_batch_size"] != 64 or group["per_gpu_batch_size"] != 16:
            raise ValueError("Expected total 80000 steps and global batch 64 on four GPUs")
        if not Path(group["output_dir"]).is_relative_to(PROJECT / "alt/XR-1" / group["name"]):
            raise ValueError("Training output is outside its task model directory")
    if [g["initial_step"] for g in groups] != [50000, 40000]:
        raise ValueError("Expected H01-H08 at 50000 and H09-H10 at 40000")
    if Path(groups[0]["source_checkpoint"]) != Path(request["source_run"]) / "checkpoint-50000":
        raise ValueError("H01-H08 handoff must use its newly saved 50000-step checkpoint")


def convert_checkpoint(group, job):
    destination = Path(group["resume_checkpoint"])
    report_file = destination / "resharding.json"
    if not report_file.exists():
        command = [str(ROOT / ".venv/bin/python"), "-B", str(ROOT / "xr1_reshard_checkpoint.py"),
                   group["source_checkpoint"], str(destination)]
        with (job / f"prepare_{group['name']}.log").open("ab", buffering=0) as stream:
            subprocess.run(command, cwd=PROJECT, env=cpu_environment(), stdout=stream,
                           stderr=subprocess.STDOUT, check=True)
    report = json.loads(report_file.read_text())
    if (report["status"] != "passed" or report["checkpoint_step"] != group["initial_step"]
            or report["target_world_size"] != 4
            or report["source_checkpoint"] != group["source_checkpoint"]
            or not report["model_parameters_equal_source"]
            or not all(row["all_master_parameters_and_moments_equal_source"]
                       for row in report["optimizer_partitions"])):
        raise ValueError(f"Invalid converted checkpoint for {group['name']}")
    return report


def execute(request_file):
    request = json.loads(request_file.read_text())
    job = request_file.parent
    validate_request(request)
    if not request.get("ready"):
        raise ValueError("The handoff configuration has not passed preflight")

    def status(state, **extra):
        report = {"status": state, "time": event_time(), "controller_pid": os.getpid(),
                  "source_run": request["source_run"], "handoff_step": 50000, **extra}
        write_json(job / "handoff_status.json", report)
        print(json.dumps(report), flush=True)

    try:
        source = Path(request["source_run"])
        source_status = json.loads((source / "run_status.json").read_text())
        if source_status["status"] not in {"stopped", "completed"}:
            raise RuntimeError("Eight-GPU source training has not stopped")
        proof = validate_training_checkpoints(source, 49999, {
            "steps": 50000, "save_steps": 10000, "gpus": list(range(8)),
        })
        write_json(job / "source_checkpoint_validation.json", proof)
        status("waiting_for_gpu_release")
        deadline = time.monotonic() + 120
        while True:
            try:
                for group in request["groups"]:
                    resources_ready(group["gpus"], group["master_port"])
                break
            except (RuntimeError, OSError):
                if time.monotonic() >= deadline:
                    raise
                time.sleep(2)
        # H09/H10's conversion is prepared while the original job is still running.
        # Start it first so its GPUs can work during the H01/H08 checkpoint conversion.
        for group in reversed(request["groups"]):
            status("preparing_four_gpu_resume", group=group["name"])
            convert_checkpoint(group, job)
            command = training_command(group)
            launcher_log = job / f"{group['name']}.launcher.log"
            with launcher_log.open("ab", buffering=0) as stream:
                child = subprocess.Popen(command, cwd=PROJECT, stdin=subprocess.DEVNULL,
                                         stdout=stream, stderr=subprocess.STDOUT,
                                         start_new_session=True, close_fds=True)
            group.update(launcher_pid=child.pid, command=command, launcher_log=str(launcher_log))
            write_json(job / f"{group['name']}.launch.json", group)
            write_json(request_file, request)
            print(json.dumps({"event": "four_gpu_training_launched", "group": group["name"],
                              "pid": child.pid, "time": event_time()}), flush=True)
        status("verifying_both_training_runs")
        deadline = time.monotonic() + 600
        verified = {}
        while len(verified) != 2:
            for group in request["groups"]:
                run = Path(group["output_dir"])
                if not (run / "run_status.json").exists():
                    if child_exited(group["launcher_pid"]):
                        raise RuntimeError(f"{group['name']} launcher exited; see {group['launcher_log']}")
                    continue
                run_status = json.loads((run / "run_status.json").read_text())
                if run_status["status"] in {"failed", "stopped"}:
                    raise RuntimeError(f"{group['name']} {run_status['status']}; see {run / 'train.log'}")
                rows = training_rows(run / "train.log")
                if not rows or rows[-1]["step"] < group["initial_step"] + 20:
                    continue
                resume = json.loads((run / "resume_state.json").read_text())
                weights = json.loads((run / "weight_loading.json").read_text())
                plan = json.loads((run / "launch_plan.json").read_text())
                if (not all(math.isfinite(row["loss"]) for row in rows)
                        or resume["checkpoint_step"] != group["initial_step"]
                        or not resume["optimizer_and_rng_restored"]
                        or weights["trainable_parameters"] != weights["total_parameters"]
                        or plan["gpus"] != group["gpus"] or plan["effective_batch_size"] != 64):
                    raise RuntimeError(f"{group['name']} resumed training health check failed")
                verified[group["name"]] = {"step": rows[-1]["step"], "loss": rows[-1]["loss"],
                                           "gpus": group["gpus"], "output_dir": str(run)}
                write_json(run / "startup_validation.json", {
                    "status": "passed", "time": event_time(), "resume_state": resume,
                    "global_step": rows[-1]["step"], "last_loss": rows[-1]["loss"],
                    "gpus": group["gpus"], "global_batch_size": 64,
                    "full_finetune": True, "target_steps": 80000,
                })
            if len(verified) != 2:
                if time.monotonic() > deadline:
                    raise TimeoutError("Training startup did not pass within ten minutes")
                time.sleep(5)
        h01 = request["groups"][0]
        write_json(ROOT / "latest_full_resume.json", {
            **h01, "source_checkpoint": h01["resume_checkpoint"], "status": "running",
            "job_dir": str(job), "target_steps": 80000, "verified_step": verified[h01["name"]]["step"],
            "watch_command": f"bash {ROOT / 'train_split_h01_h10.sh'} --watch",
        })
        status("running_both_groups", groups=verified)
    except Exception as error:
        status("failed", error=str(error))
        raise


def child_exited(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    except OSError:
        return True


def training_rows(path):
    if not path.exists():
        return []
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 65536))
        text = stream.read().decode(errors="replace")
    rows = []
    for line in text.splitlines():
        if line.startswith('{"'):
            try:
                event = json.loads(line)
                if "elapsed_training_seconds" in event:
                    rows.append(event)
            except json.JSONDecodeError:
                pass
    return rows


def watch(request_file):
    from tqdm import tqdm
    from xr1_progress import progress_snapshot

    request = json.loads(request_file.read_text())
    job = request_file.parent
    bars = []
    if sys.stderr.isatty():
        for i, group in enumerate(request["groups"]):
            bars.append(tqdm(total=80000, position=i, dynamic_ncols=True,
                             desc=f"{group['name']} GPU {group['gpus'][0]}-{group['gpus'][-1]}",
                             bar_format="{desc} {percentage:5.1f}%|{bar}| {n_fmt}/{total_fmt}{postfix}"))
    try:
        while True:
            request = json.loads(request_file.read_text())
            state = json.loads((job / "handoff_status.json").read_text())
            support_file = job / "gpu_support_status.json"
            support = json.loads(support_file.read_text()) if support_file.exists() else {}
            ended = []
            for i, group in enumerate(request["groups"]):
                run = Path(group["output_dir"])
                if (run / "run_status.json").exists():
                    step, phase, detail = progress_snapshot(run, json.loads((run / "launch_plan.json").read_text()))
                elif i == 0 and state["status"] == "waiting_for_checkpoint":
                    source = Path(request["source_run"])
                    source_plan = json.loads((source / "launch_plan.json").read_text())
                    source_plan["steps"] = 50000
                    step, _, detail = progress_snapshot(source, source_plan)
                    phase = "8 GPUs until 50000"
                else:
                    step, phase, detail = group["initial_step"], "waiting", state["status"]
                if (group["dataset"] == "h09-h10" and support.get("status") in {
                        "waiting_receiver_checkpoint", "waiting_donor", "resharding", "waiting_resources",
                        "starting_eight_gpu", "verifying_eight_gpu"}
                        and phase in {"stopped", "waiting"}):
                    phase = support["status"]
                ended.append(phase in {"completed", "failed", "stopped"})
                if bars:
                    bars[i].set_description_str(
                        f"{group['name']} GPU {group['gpus'][0]}-{group['gpus'][-1]}", refresh=False)
                    bars[i].n = step
                    bars[i].set_postfix_str(f"{phase}  {detail}", refresh=False)
                    bars[i].refresh()
                else:
                    print(f"{group['name']} GPU {group['gpus']}: {step}/80000 {phase} {detail}")
            if not bars or all(ended) or state["status"] == "failed":
                if state["status"] == "failed":
                    print(f"\nHandoff failed: {state.get('error', '')}", file=sys.stderr)
                if support.get("status") == "failed":
                    print(f"\nGPU support failed: {support.get('error', '')}", file=sys.stderr)
                return
            time.sleep(2)
    finally:
        for bar in bars:
            bar.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", type=Path)
    parser.add_argument("--watch", nargs="?", const="")
    args = parser.parse_args()
    if args.execute:
        execute(args.execute.resolve())
    elif args.watch is not None:
        try:
            watch(request_path(args.watch))
        except KeyboardInterrupt:
            pass
    else:
        parser.error("Use --watch or the scheduled controller's --execute")


if __name__ == "__main__":
    main()
