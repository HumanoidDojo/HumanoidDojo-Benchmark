"""Read the rank-zero training log and show a live terminal progress bar."""

import json
import os
import sys
import time
from datetime import timedelta

from tqdm import tqdm


def recent_events(log_path, log_offset):
    if not log_path.is_file():
        return []
    with log_path.open("rb") as stream:
        end = stream.seek(0, os.SEEK_END)
        stream.seek(min(end, max(log_offset, end - 65536)))
        lines = stream.read().split(b"\n")[:-1]
    events = []
    for line in lines:
        if line.startswith(b'{"') and line.endswith(b"}"):
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return events


def progress_snapshot(run, plan):
    status = json.loads((run / "run_status.json").read_text())
    events = recent_events(run / "train.log", status.get("log_offset", 0))
    rows = [event for event in events if "elapsed_training_seconds" in event]
    total, save_interval = plan["steps"], plan["save_steps"]
    step = rows[-1]["step"] if rows else status.get("initial_step", 0)
    details = []
    if rows:
        details.append(f"loss={rows[-1]['loss']:.4f}")
    if save_interval:
        initial = plan.get("display_initial_step", status.get("initial_step", 0))
        first_save = (initial // save_interval + 1) * save_interval
        milestones = [*range(first_save, total, save_interval), total]
        saved = sum(
            (run / f"checkpoint-{mark}" / "progress.json").is_file()
            for mark in milestones
        )
        details.append(f"save={saved}/{len(milestones)}")
        checkpoints = [event for event in events if "checkpoint_step" in event]
        if (
            status["status"] == "running"
            and checkpoints
            and checkpoints[-1].get("checkpoint_status") == "saving"
        ):
            details.append(f"writing #{checkpoints[-1]['checkpoint_step']:,}")
    if len(rows) > 1 and step < total:
        start, end = rows[max(0, len(rows) - 21)], rows[-1]
        seconds = end["elapsed_training_seconds"] - start["elapsed_training_seconds"]
        seconds -= sum(
            event.get("checkpoint_seconds", 0)
            for event in events
            if start["step"] <= event.get("checkpoint_step", 0) < step
        )
        if seconds > 0 and step > start["step"]:
            remaining = round((total - step) * seconds / (step - start["step"]))
            details.append(f"ETA {timedelta(seconds=remaining)}")
    return step, status["status"], "  ".join(details)


def show_progress(run, child=None):
    plan = json.loads((run / "launch_plan.json").read_text())
    total = plan["steps"]
    if not sys.stderr.isatty():
        step, status, detail = progress_snapshot(run, plan)
        print(f"XR-1 {step:,}/{total:,} ({step / total:.1%})  {status}  {detail}")
        return
    columns = os.get_terminal_size(sys.stderr.fileno()).columns
    with tqdm(
        total=total, ncols=columns or 88, dynamic_ncols=bool(columns), unit="step", delay=0.1,
        bar_format="{desc} {percentage:5.1f}%|{bar}| {n_fmt}/{total_fmt}{postfix}",
    ) as bar:
        while True:
            step, status, detail = progress_snapshot(run, plan)
            bar.n = min(step, total)
            bar.set_description_str("XR-1" if status == "running" else f"XR-1 {status}", refresh=False)
            bar.set_postfix_str(detail, refresh=False)
            bar.refresh()
            if status not in {"running", "starting"} or (child is not None and child.poll() is not None):
                return
            time.sleep(2)
