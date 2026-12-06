"""Extend live office runs at a complete checkpoint without resetting progress."""

import argparse
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import office_training as office
from h01_training import event_time, validate_training_checkpoints, write_json


def latest_step(run):
    path = Path(run) / "train.log"
    if not path.exists():
        return 0
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 65536))
        lines = stream.read().decode(errors="replace").splitlines()
    for line in reversed(lines):
        if line.startswith('{"step":'):
            return json.loads(line)["step"]
    return 0


def resume_command(group):
    command = office.training_command(group)
    command[command.index("--output-dir")] = "--resume"
    return command


def request_extension(path, target, selection="both"):
    path = Path(path).resolve()
    child = None
    with office.edit_manifest(path) as manifest:
        selected = [g for g in manifest["groups"] if g["id"] in office.selected_groups(selection)]
        if not selected:
            raise ValueError("The selected group is not part of this office run")
        if all(group["steps"] == target for group in selected):
            return
        old_controller = manifest.get("controller")
        if not office.alive(old_controller):
            raise RuntimeError("The existing office controller is not running")
        for group in selected:
            if target <= group["steps"]:
                raise ValueError("The new target must exceed the current target")
            if not office.alive(group.get("launcher")) or group.get("stop_requested_at"):
                raise RuntimeError(f"{group['name']} is not an active training group")
            plan = office.read_json(Path(group["output_dir"]) / "launch_plan.json")
            step, interval = latest_step(group["output_dir"]), plan["save_steps"]
            if not interval:
                raise ValueError("A full saved checkpoint is required to extend training")
            handoff = min((step // interval + 1) * interval, plan["steps"])
            group.update(steps=target, extension={
                "requested_at": event_time(), "previous_target_steps": plan["steps"],
                "target_steps": target, "checkpoint_step": handoff,
                "phase": "waiting_checkpoint",
            })
        # The supervisor and both trainers were launched in separate sessions.
        # Only replace the supervisor; SIGTERM would run its training cleanup.
        for group in manifest["groups"]:
            if old_controller["pid"] in {p["pid"] for p in office.training_processes(group)}:
                raise RuntimeError("The office controller identity overlaps a trainer")
        try:
            with (path.parent / "controller_extended.log").open("ab", buffering=0) as stream:
                child = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()),
                                          "--worker", str(path)], cwd=office.PROJECT,
                                         stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                         start_new_session=True, close_fds=True)
            if not office.alive(old_controller):
                raise RuntimeError("Office controller exited while preparing the extension")
            os.kill(old_controller["pid"], signal.SIGKILL)
            manifest.update(controller=office.process_info(child.pid), previous_controller=old_controller,
                            status="running", extension_requested_at=event_time())
        except BaseException:
            if child and child.poll() is None:
                child.terminate()
            raise


def checkpoint_proof(group):
    step = group["extension"]["checkpoint_step"]
    run = Path(group["output_dir"])
    proof = validate_training_checkpoints(run, step - 1, {
        "steps": step, "save_steps": 10000, "gpus": group["gpus"],
    })
    scheduler = run / f"checkpoint-{step}/custom_checkpoint_0.pkl"
    if not scheduler.is_file() or scheduler.stat().st_size == 0:
        raise ValueError("The handoff checkpoint has no scheduler state")
    return proof


def resume_group(path, group):
    proof = checkpoint_proof(group)
    step = group["extension"]["checkpoint_step"]
    write_json(path.parent / f"{group['name']}.checkpoint-{step}.validation.json", proof)
    office.group_update(path, group["id"], status="checkpoint_handoff")
    office.stop_group(group)
    deadline = time.monotonic() + 120
    while True:
        manifest = office.load_manifest(path)
        current = next(g for g in manifest["groups"] if g["id"] == group["id"])
        if current.get("stop_requested_at") or manifest.get("stop_requested_at"):
            return None
        try:
            office.resources_ready(group["gpus"], group["master_port"])
            break
        except (RuntimeError, OSError):
            if time.monotonic() >= deadline:
                raise
            time.sleep(1)
    with office.edit_manifest(path) as manifest:
        current = next(g for g in manifest["groups"] if g["id"] == group["id"])
        if current.get("stop_requested_at") or manifest.get("stop_requested_at"):
            current["status"] = "stopped"
            current["extension"]["phase"] = "cancelled"
            return None
        command = resume_command(current)
        log = path.parent / f"{current['name']}.resume-from{step}.log"
        with log.open("ab", buffering=0) as stream:
            child = subprocess.Popen(command, cwd=office.PROJECT, stdin=subprocess.DEVNULL,
                                     stdout=stream, stderr=subprocess.STDOUT,
                                     start_new_session=True, close_fds=True)
        current.setdefault("previous_launchers", []).append(current["launcher"])
        current.pop("torchrun", None)
        current.update(launcher=office.process_info(child.pid), status="resuming",
                       command=command, launcher_log=str(log))
        current["extension"].update(phase="resuming", resumed_from_step=step,
                                    resumed_at=event_time())
        print(json.dumps({"event": "full_state_resume_launched", "group": current["name"],
                          "checkpoint_step": step, "target_steps": current["steps"],
                          "launcher_pid": child.pid, "time": event_time()}), flush=True)
        return child


def observe_group(path, group):
    run = Path(group["output_dir"])
    status_file = run / "run_status.json"
    status = office.read_json(status_file) if status_file.exists() else {}
    own_status = status.get("launcher_pid") == group["launcher"]["pid"]
    extension = copy.deepcopy(group.get("extension", {}))
    values = {}
    if office.alive(group["launcher"]):
        phase = status.get("status", "starting") if own_status else "resuming"
        if extension.get("phase") == "resuming" and own_status and phase == "running":
            extension["phase"] = "active"
            values["extension"] = extension
        for identity in office.training_processes(group):
            if own_status and identity["pid"] == status.get("torchrun_pid"):
                values["torchrun"] = identity
    elif group.get("stop_requested_at"):
        phase = "stopped"
    elif own_status and status.get("status") == "completed" and latest_step(run) >= group["steps"]:
        phase = "completed"
    else:
        phase = "failed"
        values["error"] = f"Launcher exited before step {group['steps']}; see {group.get('launcher_log', run / 'train.log')}"
    office.group_update(path, group["id"], status=phase, **values)


def worker(path):
    path = Path(path).resolve()
    owned, outcome, error = False, "completed", None
    resumed_children = []

    def interrupted(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    try:
        with office.edit_manifest(path) as manifest:
            if manifest.get("controller", {}).get("pid") != os.getpid():
                raise RuntimeError("The extension controller was not registered")
            owned = True
            if manifest.get("stop_requested_at"):
                raise KeyboardInterrupt
            manifest.update(status="running", extension_controller_started_at=event_time())
        while True:
            for group in office.load_manifest(path)["groups"]:
                if group["status"] in office.TERMINAL:
                    continue
                if group.get("stop_requested_at"):
                    office.stop_group(group)
                    office.group_update(path, group["id"], status="stopped")
                    continue
                extension = group.get("extension", {})
                checkpoint = Path(group["output_dir"]) / f"checkpoint-{extension.get('checkpoint_step')}/progress.json"
                if extension.get("phase") == "waiting_checkpoint" and checkpoint.is_file():
                    child = resume_group(path, group)
                    if child:
                        resumed_children.append(child)
                    continue
                observe_group(path, group)
            manifest = office.load_manifest(path)
            phases = {g["status"] for g in manifest["groups"]}
            if phases <= office.TERMINAL:
                outcome = "failed" if "failed" in phases else "stopped" if "stopped" in phases else "completed"
                break
            time.sleep(0.2)
    except KeyboardInterrupt:
        outcome = "stopped"
    except Exception as exc:
        outcome, error = "failed", str(exc)
        print(f"Office extension failed: {error}", file=sys.stderr, flush=True)
    finally:
        if owned:
            if outcome != "completed":
                for group in office.load_manifest(path)["groups"]:
                    if any(office.target_alive(p) for p in office.training_processes(group)):
                        office.stop_group(group)
            for child in resumed_children:
                child.wait(timeout=5)
            with office.edit_manifest(path) as manifest:
                for group in manifest["groups"]:
                    if group["status"] not in office.TERMINAL:
                        group["status"] = "stopped" if outcome == "stopped" else "failed"
                    if outcome == "stopped" and group.get("extension") and group["extension"].get("phase") != "active":
                        group["extension"]["phase"] = "cancelled"
                manifest.update(status=outcome, ended_at=event_time())
                if error:
                    manifest["error"] = error
    return 1 if outcome == "failed" else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    raise SystemExit(worker(parser.parse_args().worker))
