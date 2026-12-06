"""Immutable 40-task / 20-trial evaluation plans and a resumable GPU queue.

The runner accepts only the accompanying native worker. A real checkpoint,
asset/initial-state admission report, and GPU admission report are mandatory.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
TASKS = tuple(f"{prefix}{i:02d}" for prefix in "HORI" for i in range(1, 11))
SCENES = dict(H="reference_apartment", O="office", R="retail", I="factory")
PROTOCOL = dict(version="guobench-full40-lossless-capture-v2", tasks=list(TASKS),
                trials_per_task=20, trials_per_checkpoint=800,
                max_control_steps=9000, control_hz=50, physics_dt=.002,
                policy_action_hz=30, execute_control_steps=10,
                recording=False, state_recording=True, visualization=False,
                http_server=False, preview=False, save_rgb=True,
                save_policy_inputs=True, online_quality_scoring=False,
                scoring_mode="centralized_after_simulation", physics_capture_hz=500,
                realtime_pacing=False, observation_renderer="isaac",
                quality_aggregation="equal-seven-available-v1-20261201",
                thresholds="unified40-20261201-including-R09",
                efficiency_reference="same-task-phase-successful-demonstrations",
                time_efficiency_unit="executed_physics_steps", control_substeps=10,
                errors="separate_from_robot_failure", success_rate="PASS/(PASS+FAIL)")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def case_seed(master, task, trial):
    # Deliberately independent of checkpoint, GPU, scheduling and restart order.
    return int.from_bytes(hashlib.sha256(f"{master}/{task}/{trial}".encode()).digest()[:8], "big") & ((1 << 63)-1)


def freeze(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=file_sha(path))


def make_plan(config_path):
    config_path = Path(config_path).resolve()
    config = read(config_path)
    if config.get("protocol", PROTOCOL) != PROTOCOL:
        raise ValueError("Protocol must match all40 x 20, 9000 steps, lossless physics and policy I/O, no video/viewer/pacing")
    root = Path(config["data_root"]).resolve()
    if os.name != "nt" and not str(root).startswith("/mnt/pfs/ct0odu/"):
        raise ValueError("This deployment must store all writable files on the persistent data volume")
    assets = read(config["assets_manifest"])
    if set(assets["tasks"]) != set(TASKS):
        raise ValueError("Assets manifest must contain exactly H01-H10/O01-O10/R01-R10/I01-I10")
    for task, spec in assets["tasks"].items():
        if spec["scene"] != SCENES[task[0]] or len(spec.get("cases", [])) != 20:
            raise ValueError(f"{task}: require correct scene and 20 independently identified initial states")
        if len({x["sha256"] for x in spec["cases"]}) != 20:
            raise ValueError(f"{task}: repeated initial states cannot be counted as independent trials")
    checkpoints = config["checkpoints"]
    if not checkpoints or len({x["id"] for x in checkpoints}) != len(checkpoints):
        raise ValueError("Register at least one checkpoint, with unique IDs")
    frozen = [freeze(config_path), freeze(config["assets_manifest"])]
    asset_files = {}
    for task, asset in assets["tasks"].items():
        model = freeze(asset["model"])
        if model["sha256"] != asset["model_sha256"]:
            raise ValueError(f"{task}: compiled model does not match its manifest")
        asset_files[model["path"]] = model
        if asset.get("reference_bank"):
            reference = freeze(asset["reference_bank"])
            if reference["sha256"] != asset["reference_bank_sha256"]:
                raise ValueError(f"{task}: frozen reference trajectories changed")
            asset_files[reference["path"]] = reference
        for case in asset["cases"]:
            state = freeze(case["path"])
            if state["sha256"] != case["sha256"]:
                raise ValueError(f"{task}: initial state does not match its manifest")
            asset_files[state["path"]] = state
            metadata = freeze(case["manifest"])
            asset_files[metadata["path"]] = metadata
    frozen.extend(asset_files.values())
    for ck in checkpoints:
        if not ck["id"] or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in ck["id"]):
            raise ValueError("Checkpoint ID may only contain letters, numbers, underscore and hyphen")
        if ck["backend"] != "Psi0":
            raise ValueError("The supplied runnable model adapter is Psi0; other families require an admitted native adapter")
        for path in ck["required_files"]:
            frozen.append(freeze(path))
    source_files=set(ROOT.glob("*.py"))|set(ROOT.glob("*.cc"))|set(ROOT.glob("*.so"))|set(ROOT.glob("*.build.json"))
    source_roots=[Path(config[key]) for key in ("scoring_dir","batch_dir","controller_dir","humanoidbench_dir") if config.get(key)]
    source_roots.extend(Path(ck["spec"]["source"]) for ck in checkpoints if ck.get("spec",{}).get("source"))
    for directory in source_roots:
        for path in directory.rglob("*"):
            if path.is_file() and path.suffix in (".py",".json",".txt",".yaml",".yml") and not any(
                    part in ("__pycache__",".git",".venv","node_modules") for part in path.relative_to(directory).parts):
                source_files.add(path)
    if config.get("sonic_root"):
        source_files.update(p for p in Path(config["sonic_root"]).rglob("*") if p.is_file() and p.suffix in (".onnx",".xml",".json"))
    frozen.extend(freeze(path) for path in sorted(source_files))
    trials = [dict(id=f"{ck['id']}/{t}/{i:02d}", checkpoint=ck["id"], task=t,
                   trial=i, seed=case_seed(config["master_seed"], t, i),
                   case_sha256=assets["tasks"][t]["cases"][i]["sha256"])
              for ck in checkpoints for t in TASKS for i in range(20)]
    plan = dict(protocol=PROTOCOL, config=config, assets=assets, trials=trials,
                frozen=list({r["path"]: r for r in frozen}.values()))
    plan["plan_sha256"] = digest(plan)
    return plan


def verify(plan):
    unsigned = {k: v for k, v in plan.items() if k != "plan_sha256"}
    if digest(unsigned) != plan["plan_sha256"] or plan["protocol"] != PROTOCOL:
        raise ValueError("Plan changed; create a new run")
    for row in plan["frozen"]:
        p = Path(row["path"])
        if not p.is_file() or p.stat().st_size != row["bytes"] or file_sha(p) != row["sha256"]:
            raise ValueError(f"Frozen input changed: {p}")


def load_results(plan, output):
    results = {}
    for trial in plan["trials"]:
        path = Path(output)/"results"/trial["id"]/"result.json"
        if path.exists():
            row = read(path)
            if (row.get("plan_sha256"), row.get("id"), row.get("seed"), row.get("case_sha256")) != (
                    plan["plan_sha256"], trial["id"], trial["seed"], trial["case_sha256"]):
                raise ValueError(f"Result identity mismatch: {path}")
            if row.get("status") not in ("PASS", "FAIL", "ERROR", "REVIEW", "INITIALIZATION_FAILED","COLLECTED","COLLECTION_ERROR"):
                raise ValueError(f"Nonterminal result cannot be reused: {path}")
            score_path=path.with_name("score.json")
            if row["status"]=="COLLECTED" and score_path.exists():
                score=read(score_path)
                trajectory=Path(row["trajectory"]).resolve()
                if (score.get("trajectory")!=str(trajectory) or
                        score.get("trajectory_manifest_sha256")!=file_sha(trajectory/"manifest.json") or
                        score.get("identity",{}).get("task")!=trial["task"] or
                        score.get("identity",{}).get("trial")!=trial["trial"] or
                        score.get("identity",{}).get("checkpoint")!=trial["checkpoint"]):
                    raise ValueError(f"Offline score identity mismatch: {score_path}")
                if score.get("status") not in ("PASS","FAIL","ERROR","REVIEW"):
                    raise ValueError(f"Invalid offline scoring status: {score_path}")
                if score.get("diagnostic_only") is not True:
                    row={**row,"collection_status":"COLLECTED","status":score["status"],
                         "task_success":score["task_success"],"scoring":score["scoring"]}
            results[trial["id"]] = row
    return results


def summarize(plan, output):
    rows = load_results(plan, output)
    checkpoints = {}
    for ck in plan["config"]["checkpoints"]:
        tasks = {}
        for task in TASKS:
            r = [row for row in rows.values() if row["checkpoint"] == ck["id"] and row["task"] == task]
            counts = Counter(row["status"] for row in r)
            valid = counts["PASS"] + counts["FAIL"]
            tasks[task] = dict(planned=20, completed=len(r), pending=20-len(r), **dict(counts),
                               success_rate=counts["PASS"]/valid if valid else None)
        r = [row for row in rows.values() if row["checkpoint"] == ck["id"]]
        counts = Counter(row["status"] for row in r)
        valid = counts["PASS"]+counts["FAIL"]
        quality = [row.get("scoring", {}).get("official_score") for row in r]
        complete = len(r) == 800
        clean = complete and valid == 800 and all(isinstance(q, (float, int)) for q in quality)
        checkpoints[ck["id"]] = dict(planned=800, completed=len(r), pending=800-len(r),
            statuses=dict(counts), success_rate=counts["PASS"]/valid if valid else None,
            valid_coverage=valid/800, complete=complete,
            benchmark_40_task_score=sum(quality)/800 if clean else None, tasks=tasks)
    report = dict(plan_sha256=plan["plan_sha256"], protocol=PROTOCOL,
                  planned=len(plan["trials"]), completed=len(rows), checkpoints=checkpoints)
    write(Path(output)/"report.json", report)
    return report


def admitted(plan):
    config = plan["config"]
    problems = []
    frozen={r["path"]:r for r in plan["frozen"]}
    expected={str(Path(p).resolve()):frozen[str(Path(p).resolve())]["sha256"]
              for ck in config["checkpoints"] for p in ck["required_files"]}
    for name in ("asset_admission", "gpu_admission"):
        path = Path(config[name])
        if not path.is_file():
            problems.append(f"missing {name}: {path}")
            continue
        row = read(path)
        if row.get("ok") is not True or row.get("protocol_sha256") != digest(PROTOCOL):
            problems.append(f"failed or incompatible {name}: {path}")
        if row.get("assets_manifest_sha256") != file_sha(config["assets_manifest"]):
            problems.append(f"{name} belongs to other assets")
        if name == "gpu_admission" and row.get("checkpoint_files") != expected:
            problems.append("GPU admission has not exercised these exact checkpoints/configuration files")
        if name == "gpu_admission" and (set(row.get("render_tasks",[]))!=set(TASKS) or row.get("lossless_capture_verified") is not True):
            problems.append("GPU admission requires all40 task render checks and verified lossless physical captures")
    if problems:
        raise RuntimeError("Formal evaluation not admitted:\n" + "\n".join(problems))


def execute(plan_path, output, gpus, resume=False):
    plan_path, output = Path(plan_path).resolve(), Path(output).resolve()
    plan = read(plan_path)
    verify(plan)
    admitted(plan)
    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError("Provide distinct GPU IDs")
    if output.exists() and not resume:
        raise FileExistsError("Use a new output directory, or --resume with its original plan")
    output.mkdir(parents=True, exist_ok=True)
    saved = output/"plan.json"
    if saved.exists() and read(saved) != plan:
        raise ValueError("Output belongs to another plan")
    write(saved, plan)
    # O_EXCL lock prevents two controllers from scheduling the same trial.
    lock = output/"controller.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    children = {}
    stop = False

    def interrupt(signum, frame):
        nonlocal stop
        stop = True

    previous = {s: signal.signal(s, interrupt) for s in (signal.SIGINT, signal.SIGTERM)}
    failed = False
    try:
        results = load_results(plan, output)
        pending = [ck for ck in plan["config"]["checkpoints"]
                   if any(t["checkpoint"] == ck["id"] and t["id"] not in results for t in plan["trials"])]
        while pending or children:
            stop = stop or (output/"STOP").exists()
            if stop:
                for child, log, ck in children.values():
                    if child.poll() is None:
                        child.terminate()
                break
            for gpu in gpus:
                if gpu not in children and pending:
                    ck = pending.pop(0)
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), GUOBENCH_PHYSICAL_GPU=str(gpu), PYTHONUNBUFFERED="1",
                        PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                        OPENBLAS_NUM_THREADS="1", GUOBENCH_HEADLESS="1", GUOBENCH_FULLSPEED="1")
                    cache = Path(plan["config"]["data_root"])/"cache"/f"gpu-{gpu}"
                    for key, subdir in {"HOME":"home", "XDG_CACHE_HOME":"xdg", "TMPDIR":"tmp",
                                       "HF_HOME":"hf", "CUDA_CACHE_PATH":"cuda", "TORCH_HOME":"torch"}.items():
                        p=cache/subdir; p.mkdir(parents=True,exist_ok=True); env[key]=str(p)
                    logpath = output/"logs"/f"{ck['id']}.log"
                    logpath.parent.mkdir(exist_ok=True)
                    log = logpath.open("ab")
                    child = subprocess.Popen([plan["config"]["sim_python"], "-B", "-u",
                        str(ROOT/"native_worker.py"), "--plan", str(saved), "--output", str(output),
                        "--checkpoint", ck["id"]], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                    children[gpu] = child, log, ck
            for gpu, (child, log, ck) in list(children.items()):
                if child.poll() is not None:
                    log.close()
                    if child.returncode:
                        failed = True
                        write(output/"worker_errors"/f"{ck['id']}.json",
                              dict(checkpoint=ck["id"], exit_code=child.returncode,
                                   pending_trials_preserved=True))
                    del children[gpu]
            summarize(plan, output)
            time.sleep(1)  # Queue/report housekeeping only; physics has no wall-clock pacing.
        report = summarize(plan, output)
        write(output/"run_status.json", dict(status="stopped" if stop else "incomplete" if failed or report["completed"] != report["planned"] else "complete",
              completed=report["completed"], planned=report["planned"]))
    finally:
        for child, log, ck in children.values():
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                child.kill(); child.wait()
            log.close()
        lock.unlink(missing_ok=True)
        for s, handler in previous.items(): signal.signal(s, handler)


def main():
    if len(sys.argv)>1 and sys.argv[1] == "scene-queue":
        from scene_queue import main as scene_main
        return scene_main(sys.argv[2:])
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan");plan.add_argument("--config", type=Path, required=True);plan.add_argument("--output",type=Path,required=True)
    run = sub.add_parser("run");run.add_argument("--plan",type=Path,required=True);run.add_argument("--output",type=Path,required=True);run.add_argument("--gpus",type=int,nargs="+",default=list(range(8)));run.add_argument("--resume",action="store_true")
    report = sub.add_parser("report");report.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    if a.command == "plan":
        if a.output.exists():raise FileExistsError(a.output)
        value=make_plan(a.config);write(a.output,value);print(json.dumps(dict(plan=str(a.output),trials=len(value["trials"]))))
    elif a.command == "run":execute(a.plan,a.output,a.gpus,a.resume)
    else:print(json.dumps(summarize(read(a.output/"plan.json"),a.output),ensure_ascii=False))


if __name__ == "__main__":main()
