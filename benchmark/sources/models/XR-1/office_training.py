"""Fresh office XR-1 training: O01-O08 on GPUs 0-3, O09-O10 on GPUs 4-7."""

import argparse
from contextlib import contextmanager
import copy
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from h01_training import DATASET_GROUPS, PRETRAINED, PROJECT, ROOT, event_time, resources_ready, write_json

OFFICE_OUTPUT = PROJECT / "alt/XR-1/office"
GROUPS = {
    "o01-o08": {"name": "O01_O08", "dataset": "office-o01-o08",
                "gpus": [0, 1, 2, 3], "master_port": 29673},
    "o09-o10": {"name": "O09_O10", "dataset": "office-o09-o10",
                "gpus": [4, 5, 6, 7], "master_port": 29674},
}
TERMINAL = {"completed", "failed", "stopped"}
DEFAULT_STEPS = 80000


def selected_groups(selection):
    return list(GROUPS) if selection == "both" else [selection]


def make_groups(selection, run_id, steps=DEFAULT_STEPS):
    return [{**copy.deepcopy(GROUPS[key]), "id": key, "steps": steps,
             "effective_batch_size": 64, "per_gpu_batch_size": 16,
             "initial_checkpoint": str(PRETRAINED), "initial_step": 0,
             "output_dir": str(OFFICE_OUTPUT / GROUPS[key]["name"] / f"train{steps // 1000}k_batch64_4gpu_{run_id}"),
             "status": "pending"} for key in selected_groups(selection)]


def training_command(group):
    return ["bash", str(ROOT / "train_h01.sh"), "--dataset", group["dataset"],
            "--gpus", ",".join(map(str, group["gpus"])),
            "--master-port", str(group["master_port"]),
            "--global-batch-size", "64", "--per-gpu-batch-size", "16",
            "--steps", str(group["steps"]), "--output-dir", group["output_dir"]]


def process_info(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return {"pid": int(pid), "start_ticks": int(fields[19]),
                "pgid": int(fields[2]), "state": fields[0]}
    except (OSError, IndexError, ValueError):
        return None


def alive(identity):
    current = process_info(identity["pid"]) if identity else None
    return bool(current and current["state"] != "Z" and current["start_ticks"] == identity["start_ticks"])


def target_alive(identity):
    if not identity or identity.get("pgid") != identity["pid"]:
        return alive(identity)
    leader = process_info(identity["pid"])
    if leader and leader["start_ticks"] != identity["start_ticks"]:
        return False
    # A process group can outlive its leader; CUDA/data-loader workers still
    # belong to this dedicated session after torchrun itself exits.
    for path in Path("/proc").iterdir():
        if path.name.isdigit():
            member = process_info(int(path.name))
            if (member and member["state"] != "Z" and member["pgid"] == identity["pid"]
                    and member["start_ticks"] >= identity["start_ticks"]):
                return True
    return False


def read_json(path):
    return json.loads(Path(path).read_text())


def load_manifest(path):
    path = Path(path).resolve()
    if not path.is_relative_to((OFFICE_OUTPUT / "runs").resolve()) or path.name != "run_manifest.json":
        raise ValueError("Select an office run manifest under alt/XR-1/office/runs")
    manifest = read_json(path)
    if manifest.get("scene") != "office" or not manifest.get("groups"):
        raise ValueError("Not an office training manifest")
    seen = set()
    for group in manifest["groups"]:
        definition = GROUPS[group["id"]]
        if group["id"] in seen or any(group[key] != definition[key] for key in ("name", "dataset", "gpus", "master_port")):
            raise ValueError("Office group identity or GPU assignment does not match")
        if not Path(group["output_dir"]).resolve().is_relative_to((OFFICE_OUTPUT / definition["name"]).resolve()):
            raise ValueError("Office output is outside its task directory")
        seen.add(group["id"])
    return manifest


@contextmanager
def edit_manifest(path):
    with Path(path).with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = load_manifest(path)
        yield manifest
        write_json(path, manifest)


def group_update(path, key, **values):
    with edit_manifest(path) as manifest:
        group = next(group for group in manifest["groups"] if group["id"] == key)
        group.update(values)


def find_report(text, required_key):
    decoder = json.JSONDecoder()
    for match in re.finditer(r"(?m)^\{", text):
        try:
            value, _ = decoder.raw_decode(text[match.start():])
            if isinstance(value, dict) and required_key in value:
                return value
        except json.JSONDecodeError:
            pass
    raise ValueError(f"Training output has no {required_key} report")


def check_plan(text, group):
    plan = find_report(text, "model")
    expected = {"gpus": group["gpus"], "master_port": group["master_port"],
                "steps": group["steps"], "initial_step": 0, "resume_checkpoint": None,
                "initial_checkpoint": str(PRETRAINED), "effective_batch_size": 64,
                "per_gpu_batch_size": 16, "gradient_accumulation_steps": 1,
                "world_size": 4, "smoke_steps": 0, "save_steps": 10000,
                "bf16": True, "deepspeed_zero_stage": 2, "learning_rate": 1e-4,
                "full_finetune": True, "freeze_vision_encoder": False,
                "freeze_language_encoder": False, "train_expert_only": False,
                "preserve_normalization": False, "output_dir": group["output_dir"]}
    for key, value in expected.items():
        if plan.get(key) != value:
            raise ValueError(f"{group['name']}: unexpected {key}: {plan.get(key)!r}")
    data = json.loads(next(line[5:] for line in text.splitlines() if line.startswith("DATA ")))
    expected_sources = [str(path) for path in DATASET_GROUPS[group["dataset"]][1]]
    if [row["dataset_path"] for row in data["datasets"]] != expected_sources:
        raise ValueError("Office plan does not include exactly its configured full datasets")
    if (data["state_dim"], data["action_dim"], data["fps"], data["action_horizon"]) != (46, 78, 50, 50):
        raise ValueError("Office state/action or sampling configuration differs")
    if "--nproc_per_node=4" not in plan["command"]:
        raise ValueError("Office training must launch four distributed workers")
    return {"status": "passed", "group": group["name"], "plan": plan, "data": data}


def run_check(group, mode, log_path=None):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    result = subprocess.run([*training_command(group), f"--{mode}"], cwd=PROJECT, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if log_path:
        Path(log_path).write_text(result.stdout)
    if result.returncode:
        raise RuntimeError(f"{group['name']} {mode} failed:\n{result.stdout[-6000:]}")
    if mode == "dry-run":
        return check_plan(result.stdout, group)
    report = find_report(result.stdout, "cpu_data_validation")
    for key in ("cpu_data_validation", "actual_video_decode", "episode_padding", "tokenizer", "checkpoint_tensor_shapes"):
        if report.get(key) != "passed":
            raise ValueError(f"{group['name']} failed CPU check: {key}")
    if report["trainable_parameters"] != report["total_parameters"] or report["gpu_training"] != "not_run":
        raise ValueError("Expected full finetuning validation without GPU training")
    return {"status": "passed", "group": group["name"], "validation": report}


def training_processes(group):
    targets = []
    if group.get("launcher"):
        targets.append(group["launcher"])
    if group.get("torchrun"):
        targets.append(group["torchrun"])
    status_file = Path(group["output_dir"]) / "run_status.json"
    if status_file.exists():
        status = read_json(status_file)
        pid = status.get("torchrun_pid")
        identity = process_info(pid) if pid else None
        try:
            args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        except OSError:
            args = []
        if identity and identity["pgid"] == pid and str(Path(group["output_dir"]) / "launch_plan.json").encode() in args:
            targets.append(identity)
    return targets


def stop_group(group, timeout=32):
    targets, signalled = {}, set()
    deadline = time.monotonic() + timeout
    while True:
        for identity in training_processes(group):
            targets[(identity["pid"], identity["start_ticks"])] = identity
        living = [identity for identity in targets.values() if target_alive(identity)]
        if not living:
            return
        for identity in living:
            key = identity["pid"], identity["start_ticks"]
            if key not in signalled:
                try:
                    if identity["pgid"] == identity["pid"]:
                        os.killpg(identity["pid"], signal.SIGTERM)
                    else:
                        os.kill(identity["pid"], signal.SIGTERM)
                except ProcessLookupError:
                    pass
                signalled.add(key)
        if time.monotonic() >= deadline:
            for identity in living:
                if target_alive(identity):
                    try:
                        if identity["pgid"] == identity["pid"]:
                            os.killpg(identity["pid"], signal.SIGKILL)
                        else:
                            os.kill(identity["pid"], signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            limit = time.monotonic() + 5
            while any(target_alive(identity) for identity in living) and time.monotonic() < limit:
                time.sleep(0.1)
            if any(target_alive(identity) for identity in living):
                raise RuntimeError("An office training process has not exited after termination")
            return
        time.sleep(0.1)


def resolve_run(value):
    if value:
        path = Path(value).resolve()
        return path / "run_manifest.json" if path.is_dir() else path
    return Path(read_json(OFFICE_OUTPUT / "latest_run.json")["manifest"])


def launch(selection, steps=DEFAULT_STEPS):
    run_id = datetime.now(ZoneInfo("Asia/Singapore")).strftime("%Y%m%d_%H%M%S_%f") + "_" + socket.gethostname()
    path = OFFICE_OUTPUT / "runs" / run_id / "run_manifest.json"
    path.parent.mkdir(parents=True, exist_ok=False)
    manifest = {"scene": "office", "created_at": event_time(), "status": "starting",
                "groups": make_groups(selection, run_id, steps)}
    write_json(path, manifest)
    child = None
    try:
        with edit_manifest(path) as manifest:
            with (path.parent / "controller.log").open("ab", buffering=0) as stream:
                child = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), "--worker", str(path)],
                                         cwd=PROJECT, stdin=subprocess.DEVNULL, stdout=stream,
                                         stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
            manifest["controller"] = process_info(child.pid)
        write_json(OFFICE_OUTPUT / "latest_run.json", {"manifest": str(path)})
    except BaseException:
        if child and child.poll() is None:
            child.terminate()
        raise
    return path


def worker(path):
    children = []
    outcome, error = "completed", None

    def interrupted(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    try:
        with edit_manifest(path) as manifest:
            if manifest.get("controller", {}).get("pid") != os.getpid():
                raise RuntimeError("Office controller was not registered by its launcher")
            if manifest.get("stop_requested_at"):
                raise KeyboardInterrupt
            manifest.update(status="checking", controller_started_at=event_time())
        for group in load_manifest(path)["groups"]:
            current = next(g for g in load_manifest(path)["groups"] if g["id"] == group["id"])
            if current.get("stop_requested_at"):
                group_update(path, group["id"], status="stopped")
                continue
            group_update(path, group["id"], status="checking")
            report = run_check(group, "dry-run", path.parent / f"{group['name']}.preflight.log")
            write_json(path.parent / f"{group['name']}.preflight.json", report)
            group_update(path, group["id"], status="ready")
        # Validate both GPU allocations before starting either training group.
        for group in load_manifest(path)["groups"]:
            if not group.get("stop_requested_at"):
                resources_ready(group["gpus"], group["master_port"])
        for key in [group["id"] for group in load_manifest(path)["groups"]]:
            with edit_manifest(path) as manifest:
                group = next(g for g in manifest["groups"] if g["id"] == key)
                if manifest.get("stop_requested_at") or group.get("stop_requested_at"):
                    group["status"] = "stopped"
                    continue
                command = training_command(group)
                log_path = path.parent / f"{group['name']}.launcher.log"
                with log_path.open("ab", buffering=0) as stream:
                    child = subprocess.Popen(command, cwd=PROJECT, stdin=subprocess.DEVNULL,
                                             stdout=stream, stderr=subprocess.STDOUT,
                                             start_new_session=True, close_fds=True)
                group.update(launcher=process_info(child.pid), command=command,
                             launcher_log=str(log_path), status="starting")
                children.append((copy.deepcopy(group), child))
                manifest["status"] = "running"
        while any(child.poll() is None for _, child in children):
            with edit_manifest(path) as manifest:
                for launched, child in children:
                    group = next(g for g in manifest["groups"] if g["id"] == launched["id"])
                    status_file = Path(group["output_dir"]) / "run_status.json"
                    status = read_json(status_file) if status_file.exists() else {}
                    for identity in training_processes(group):
                        if identity["pid"] == status.get("torchrun_pid"):
                            group["torchrun"] = identity
                    code = child.poll()
                    if code is None:
                        group["status"] = "stopping" if group.get("stop_requested_at") else status.get("status", "starting")
                    else:
                        group["status"] = ("stopped" if group.get("stop_requested_at") else
                                           "completed" if code == 0 and status.get("status") == "completed" else "failed")
                        group["exit_code"] = code
            time.sleep(1)
        with edit_manifest(path) as manifest:
            for launched, child in children:
                group = next(g for g in manifest["groups"] if g["id"] == launched["id"])
                status_file = Path(group["output_dir"]) / "run_status.json"
                status = read_json(status_file) if status_file.exists() else {}
                group["status"] = ("stopped" if group.get("stop_requested_at") else
                                   "completed" if child.returncode == 0 and status.get("status") == "completed" else "failed")
                group["exit_code"] = child.returncode
            states = {group["status"] for group in manifest["groups"]}
            outcome = "failed" if "failed" in states else "stopped" if "stopped" in states else "completed"
    except KeyboardInterrupt:
        outcome = "stopped"
    except Exception as exc:
        outcome, error = "failed", str(exc)
        print(f"Office launch failed: {error}", file=sys.stderr, flush=True)
    finally:
        for group, child in children:
            saved = next(g for g in load_manifest(path)["groups"] if g["id"] == group["id"])
            group = {**group, **saved}
            if any(target_alive(identity) for identity in training_processes(group)):
                stop_group(group)
            if child.poll() is None:
                child.wait(timeout=5)
        with edit_manifest(path) as manifest:
            for group in manifest["groups"]:
                if group["status"] not in TERMINAL:
                    group["status"] = "stopped" if outcome == "stopped" or group.get("stop_requested_at") else "failed"
            manifest.update(status=outcome, ended_at=event_time())
            if error:
                manifest["error"] = error
    return 1 if outcome == "failed" else 0


def stop(path, selection):
    keys = selected_groups(selection)
    with edit_manifest(path) as manifest:
        chosen = [group for group in manifest["groups"] if group["id"] in keys]
        if not chosen:
            raise ValueError("The selected group is not part of this office run")
        if all(group["status"] in TERMINAL and not any(target_alive(p) for p in training_processes(group)) for group in chosen):
            print("The selected office groups have already stopped")
            return
        for group in chosen:
            if group["status"] not in TERMINAL:
                group["stop_requested_at"] = event_time()
                group["status"] = "stopping"
                if group.get("extension") and group["extension"].get("phase") != "active":
                    group["extension"]["phase"] = "cancelled"
        stop_all = all(group["status"] in TERMINAL or group.get("stop_requested_at")
                       for group in manifest["groups"])
        if stop_all:
            manifest["stop_requested_at"] = event_time()
        controller = manifest.get("controller")
    if stop_all and alive(controller):
        try:
            os.kill(controller["pid"], signal.SIGTERM)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + 35
        while alive(controller) and time.monotonic() < deadline:
            time.sleep(0.1)
    # This also handles a controller that exited before its training children.
    for group in chosen:
        stop_group(group)
    with edit_manifest(path) as manifest:
        for group in manifest["groups"]:
            if group["id"] in keys and group.get("stop_requested_at"):
                group["status"] = "stopped"
        if all(group["status"] in TERMINAL for group in manifest["groups"]):
            manifest.update(status="stopped", ended_at=event_time())
    print(f"Office training stopped: {', '.join(group['name'] for group in chosen)}")


def snapshots(path, selection):
    from xr1_progress import progress_snapshot

    manifest = load_manifest(path)
    rows = []
    for group in manifest["groups"]:
        if group["id"] not in selected_groups(selection):
            continue
        run = Path(group["output_dir"])
        if (run / "run_status.json").exists() and (run / "launch_plan.json").exists():
            display_plan = read_json(run / "launch_plan.json")
            display_plan.update(steps=group["steps"], display_initial_step=group.get("initial_step", 0))
            step, phase, detail = progress_snapshot(run, display_plan)
            if group["status"] in {"checkpoint_handoff", "resuming"}:
                phase = group["status"]
            if group["status"] in TERMINAL and not any(target_alive(p) for p in training_processes(group)):
                phase = group["status"]
        else:
            step, phase, detail = 0, group["status"], ""
        if (phase not in TERMINAL and "controller" in manifest and not alive(manifest["controller"])
                and not any(target_alive(p) for p in training_processes(group))):
            phase = "stopped" if group.get("stop_requested_at") else "failed"
            detail = detail + "  controller exited; see controller.log"
        rows.append({"id": group["id"], "name": group["name"], "gpus": group["gpus"],
                     "step": step, "total": group["steps"], "status": phase, "detail": detail})
    if not rows:
        raise ValueError("The selected group is not part of this office run")
    return rows


def watch(path, selection):
    from tqdm import tqdm

    rows = snapshots(path, selection)
    if not sys.stderr.isatty():
        for row in rows:
            print(f"{row['name']} GPU {row['gpus']}: {row['step']}/{row['total']} {row['status']} {row['detail']}")
        return
    bars = [tqdm(total=row["total"], position=i, dynamic_ncols=True,
                 desc=f"{row['name']} GPU {row['gpus'][0]}-{row['gpus'][-1]}",
                 bar_format="{desc} {percentage:5.1f}%|{bar}| {n_fmt}/{total_fmt}{postfix}")
            for i, row in enumerate(rows)]
    try:
        while True:
            rows = snapshots(path, selection)
            for bar, row in zip(bars, rows, strict=True):
                bar.total = row["total"]
                bar.n = min(row["step"], row["total"])
                bar.set_postfix_str(f"{row['status']}  {row['detail']}", refresh=False)
                bar.refresh()
            if all(row["status"] in TERMINAL for row in rows):
                manifest = load_manifest(path)
                if manifest.get("error"):
                    print(f"\n{manifest['error']}", file=sys.stderr)
                return
            time.sleep(2)
    finally:
        for bar in bars:
            bar.close()


def main():
    parser = argparse.ArgumentParser(prog="train_office_split.sh", description=__doc__)
    parser.add_argument("--group", choices=("both", *GROUPS), default="both")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="Total steps for a fresh run (default: 80000)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="Check both plans on CPU without starting training")
    modes.add_argument("--validate", action="store_true", help="Validate full data, video, tokenizer and model shapes on CPU")
    modes.add_argument("--watch", action="store_true", help="Reconnect to the office terminal progress bars")
    modes.add_argument("--stop", action="store_true", help="Stop only the selected office run's processes")
    modes.add_argument("--extend-steps", type=int, metavar="TOTAL", help="Extend the current run at its next complete checkpoint")
    modes.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--run", type=Path, help="Office run directory or manifest for --watch/--stop/--extend-steps; defaults to latest")
    args = parser.parse_args()
    if args.run and not (args.watch or args.stop or args.extend_steps is not None):
        parser.error("--run is only used with --watch, --stop or --extend-steps")
    if args.steps <= 0 or (args.extend_steps is not None and args.extend_steps <= 0):
        parser.error("Training steps must be positive")
    try:
        if args.worker:
            return worker(args.worker.resolve())
        if args.dry_run or args.validate:
            mode = "dry-run" if args.dry_run else "validate"
            for group in make_groups(args.group, "check", args.steps):
                print(json.dumps(run_check(group, mode), ensure_ascii=False), flush=True)
        elif args.watch or args.stop or args.extend_steps is not None:
            path = resolve_run(args.run)
            load_manifest(path)
            if args.extend_steps is not None:
                from office_extension import request_extension

                request_extension(path, args.extend_steps, args.group)
                print(f"Office target extended to {args.extend_steps} steps; full-state resume is scheduled at the next checkpoint")
            elif args.stop:
                stop(path, args.group)
            else:
                watch(path, args.group)
        else:
            path = launch(args.group, args.steps)
            print(f"Office run: {path.parent}", flush=True)
            print(f"Progress: bash {ROOT / 'train_office_split.sh'} --watch --run {path.parent}", flush=True)
            if sys.stderr.isatty():
                watch(path, args.group)
    except KeyboardInterrupt:
        # The detached controller owns training; closing a progress view leaves it running.
        return 0
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"Office: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
