#!/usr/bin/env python3
"""Prepare 50 Hz Apartment or Office datasets for the LocoManiLab SONIC recipe."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

PROJECT = Path(__file__).resolve().parent
LOCOMANILAB = Path("/gaozt-test1/projects/LocoManiLab")
SOURCE = Path("/gaozt-test1/guoerxin/guobench/Dataset.v1/apartment/50Hz")
OFFICE_SOURCE = SOURCE.parents[1] / "office" / "50Hz"
OFFICE_GROUP = "office_o01_o10_50hz"
APARTMENT_GROUPS = {
    "apartment_h01_h08_50hz": range(1, 9),
    "apartment_h09_h10_50hz": range(9, 11),
}
GROUPS = {**APARTMENT_GROUPS, OFFICE_GROUP: range(1, 11)}
EGO_VIEW = "observation.images.ego_view"
SIGNALS = {
    "observation.state": 43,
    "action.motion_token": 64,
    "teleop.left_hand_joints": 7,
    "teleop.right_hand_joints": 7,
}
REINDEX = ("index", "episode_index", "task_index")
COLUMNS = (*SIGNALS, "timestamp", "frame_index", *REINDEX)

sys.path.insert(0, str(LOCOMANILAB / "src"))
from locomanilab.data.paths import staged_output
from locomanilab.data.prepare import (
    Source,
    build_task_table,
    column_stats,
    group_feature,
    load_jsonl,
    parquet_path,
    video_paths,
)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_jsonl(path, rows):
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def task_path(source_root, task, prefix):
    task_id = f"{prefix}{task:02d}"
    matches = sorted(source_root.glob(f"{task_id}_*"))
    if len(matches) != 1:
        raise ValueError(f"Expected one source for {task_id}, found {matches}")
    return matches[0]


def source_contract(source):
    if source.info["fps"] != 50 or source.info["codebase_version"] != "v2.1":
        raise ValueError(f"{source.path}: expected LeRobot v2.1 at 50 Hz")
    features = {name: source.info["features"][name] for name in (*COLUMNS, EGO_VIEW)}
    for name, width in SIGNALS.items():
        if features[name]["shape"] != [width]:
            raise ValueError(f"{source.path}: unexpected shape for {name}")
    modality = {
        section: {
            name: spec
            for name, spec in groups.items()
            if group_feature(section, spec) in features
        }
        for section, groups in source.modality.items()
    }
    return features, modality


def write_episode(source, row, old_stats, index, start, output, info, task_labels):
    old_index = row["episode_index"]
    length = row["length"]
    path = parquet_path(source.path, source.info, old_index)
    table = pq.read_table(path, columns=list(COLUMNS), use_threads=False).replace_schema_metadata()
    if len(table) != length or not length:
        raise ValueError(f"{path}: episode metadata length does not match Parquet")
    frames = np.arange(length, dtype=np.int64)
    if not np.array_equal(table["frame_index"].to_numpy(), frames):
        raise ValueError(f"{path}: frame_index is not contiguous")
    if not np.all(table["episode_index"].to_numpy() == old_index):
        raise ValueError(f"{path}: input episode indices are inconsistent")
    timestamps = table["timestamp"].to_numpy()
    if not np.allclose(timestamps, frames / 50, rtol=0, atol=5e-5):
        raise ValueError(f"{path}: timestamps are not on the 50 Hz grid")
    for column, width in SIGNALS.items():
        values = table[column].combine_chunks().flatten().to_numpy()
        if values.size != length * width or not np.isfinite(values).all():
            raise ValueError(f"{path}: invalid values in {column}")
    task_ids = table["task_index"].to_numpy()
    try:
        task_remap = {int(key): source.task_map[key] for key in np.unique(task_ids)}
    except KeyError as exc:
        raise ValueError(f"{path}: undeclared task index {exc}") from exc
    tasks = np.fromiter((task_remap[key] for key in task_ids), np.int64, count=length)
    stats = {key: old_stats[key] for key in (*SIGNALS, "timestamp", "frame_index")}
    if EGO_VIEW in old_stats:
        stats[EGO_VIEW] = old_stats[EGO_VIEW]
    for name, values in zip(REINDEX, (start + frames, np.full(length, index), tasks)):
        table = table.set_column(table.schema.get_field_index(name), name, pa.array(values, type=pa.int64()))
        stats[name] = {**column_stats(values[:, None]), "count": [length]}
    parquet = parquet_path(output, info, index)
    parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, parquet, compression="zstd")
    old_video = video_paths(source.path, source.info, old_index)[EGO_VIEW]
    new_video = video_paths(output, info, index)[EGO_VIEW]
    new_video.parent.mkdir(parents=True, exist_ok=True)
    new_video.symlink_to(os.path.relpath(old_video, start=new_video.parent))
    return (
        {"episode_index": index, "length": length, "tasks": [task_labels[t] for t in sorted(set(tasks))]},
        {"episode_index": index, "stats": stats},
        {"episode_index": index, "source": str(source.path), "source_episode_index": old_index},
    )


def prepare_group(source_paths, destination, workers):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        sources = list(pool.map(Source.load, source_paths))
        features, modality = source_contract(sources[0])
        for source in sources[1:]:
            if source_contract(source) != (features, modality):
                raise ValueError(f"{source.path}: SONIC feature or modality declarations differ")
        tasks = build_task_table(sources, overrides=None)
        task_labels = {task["task_index"]: task["task"] for task in tasks}
        info = {
            "codebase_version": "v2.1",
            "robot_type": "unitree_g1_sonic",
            "fps": 50,
            "chunks_size": 1000,
            "data_path": sources[0].info["data_path"],
            "video_path": sources[0].info["video_path"],
            "features": features,
            "prepared_from": [str(path) for path in source_paths],
        }
        with staged_output(source_paths, destination) as output:
            jobs = []
            frame_start = 0
            for source in sources:
                stats_by_episode = {
                    row["episode_index"]: row["stats"]
                    for row in load_jsonl(source.path / "meta" / "episodes_stats.jsonl")
                }
                for row in source.episodes_meta:
                    old_stats = stats_by_episode[row["episode_index"]]
                    jobs.append(pool.submit(
                        write_episode, source, row, old_stats, len(jobs), frame_start,
                        output, info, task_labels,
                    ))
                    frame_start += row["length"]
            rows = [job.result() for job in jobs]
            episode_count = len(rows)
            info.update(
                total_episodes=episode_count,
                total_frames=frame_start,
                total_tasks=len(tasks),
                total_videos=episode_count,
                total_chunks=math.ceil(episode_count / info["chunks_size"]),
                splits={"train": f"0:{episode_count}"},
            )
            meta = output / "meta"
            meta.mkdir()
            write_json(meta / "info.json", info)
            write_json(meta / "modality.json", modality)
            write_jsonl(meta / "episodes.jsonl", (row[0] for row in rows))
            write_jsonl(meta / "episodes_stats.jsonl", (row[1] for row in rows))
            write_jsonl(meta / "episode_sources.jsonl", (row[2] for row in rows))
            write_jsonl(meta / "tasks.jsonl", tasks)
    print(f"{destination}: {episode_count} episodes, {frame_start} frames, {len(tasks)} tasks", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Override the selected group's dataset root")
    parser.add_argument("--output", type=Path, default=PROJECT / "datasets")
    parser.add_argument("--group", choices=GROUPS)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    for group in (args.group,) if args.group else APARTMENT_GROUPS:
        prefix, default_source = ("O", OFFICE_SOURCE) if group == OFFICE_GROUP else ("H", SOURCE)
        source = (args.source or default_source).resolve()
        sources = [task_path(source, task, prefix) for task in GROUPS[group]]
        prepare_group(sources, args.output / group, args.workers)


if __name__ == "__main__":
    main()
