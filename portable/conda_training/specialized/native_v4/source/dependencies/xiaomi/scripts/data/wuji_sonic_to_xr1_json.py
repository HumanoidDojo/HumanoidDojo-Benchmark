"""Convert the existing packed S02 LeRobot data to explicit Wuji20 XR1 episodes."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mibot.utils import wuji
from locomanilab_sonic_to_xr1_json import PROMPT_TEMPLATE


def read_groups(table, modality, section, groups):
    parts = []
    for name, expected in groups:
        spec = modality[section][name]
        start, end = spec["start"], spec["end"]
        if start < 0 or end - start != expected.stop - expected.start:
            raise ValueError(f"Wrong width for {section}.{name}: {spec}")
        values = np.asarray(table[spec["original_key"]].to_pylist(), dtype=np.float32)
        if values.ndim != 2 or end > values.shape[-1]:
            raise ValueError(f"Invalid source slice for {section}.{name}")
        parts.append(wuji.finite_array(values[:, start:end], (len(table), end-start), name))
    return np.concatenate(parts, axis=1)


def convert_table(table, modality, info, video, task, episode_id):
    if not len(table):
        raise ValueError("Empty episode")
    if not np.array_equal(table["frame_index"].to_numpy(), np.arange(len(table))):
        raise ValueError("frame_index must be contiguous from zero")
    if not np.all(table["episode_index"].to_numpy() == episode_id):
        raise ValueError("episode_index disagrees with episode metadata")
    times = table["timestamp"].to_numpy()
    if not np.isfinite(times).all() or not np.allclose(np.diff(times), 1 / info["fps"], atol=1e-4):
        raise ValueError("timestamp spacing disagrees with fps")
    state = read_groups(table, modality, "state", wuji.STATE_GROUPS_SONIC)
    if not np.allclose(np.linalg.norm(state[:, 69:72], axis=1), 1, atol=0.03):
        raise ValueError("Invalid projected gravity")
    groups = [(name.removeprefix("action."), slc) for name, slc in wuji.ACTION_OUTPUT_KEYS]
    action = read_groups(table, modality, "action", groups)
    return {
        "embodiment": wuji.EMBODIMENT, "fps": info["fps"],
        "trajectory_type": "success", "time": f"episode_{episode_id:06d}",
        "num_frames": len(table), "source_episode_index": episode_id,
        "instruction": {"general": [{"images": ["observations.ego"], "conversations": [
            {"from": "human", "value": PROMPT_TEMPLATE.format(task=task)},
            {"from": "gpt", "value": ""},
        ]}]},
        "observations": {"ego": [{"path": str(video), "start": 0, "crop_bbox": None}]},
        "proprios": {"joint_pos": state.tolist()},
        "actions": {name.removeprefix("action."): action[:, slc].tolist()
                    for name, slc in wuji.ACTION_OUTPUT_KEYS},
    }


def convert(data_root, out_dir, verify_frames=False):
    data_root, out_dir = Path(data_root).resolve(), Path(out_dir).resolve()
    if out_dir.exists():
        raise FileExistsError(out_dir)
    meta = data_root / "meta"
    info = json.loads((meta / "info.json").read_text())
    if info.get("robot_type") != wuji.EMBODIMENT or info.get("fps", 0) <= 0:
        raise ValueError("Expected g1_sonic_wuji20 dataset with positive fps")
    collection = info["collection_info"]
    if collection.get("hand_unit") != "rad":
        raise ValueError("Expected absolute Wuji joint targets in radians")
    for side in ("left", "right"):
        names = [f"{side}_finger{finger}_joint{joint}" for finger in range(1, 6) for joint in range(1, 5)]
        if collection.get(f"{side}_joint_names") != names:
            raise ValueError(f"Unexpected Wuji v1 {side} joint ordering")
    modality = json.loads((meta / "modality.json").read_text())
    tasks = {int(row["task_index"]): row["task"] for row in
             map(json.loads, (meta / "tasks.jsonl").read_text().splitlines())}
    episodes = [json.loads(line) for line in (meta / "episodes.jsonl").read_text().splitlines() if line.strip()]
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=out_dir.name + ".building-", dir=out_dir.parent))
    frames = 0
    try:
        for episode in episodes:
            idx = episode["episode_index"]
            fields = dict(episode_index=idx, episode_chunk=idx // info["chunks_size"],
                          video_key=modality["video"]["ego_view"]["original_key"])
            parquet = data_root / info["data_path"].format(**fields)
            video = (data_root / info["video_path"].format(**fields)).resolve()
            if not video.is_file():
                raise FileNotFoundError(video)
            table = pq.read_table(parquet)
            if len(table) != episode["length"]:
                raise ValueError(f"Episode length mismatch: {idx}")
            ids = np.unique(table["task_index"].to_numpy())
            if len(ids) != 1 or int(ids[0]) not in tasks:
                raise ValueError("Expected one known task per episode")
            if verify_frames:
                probe = json.loads(subprocess.check_output([
                    "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                    "-show_entries", "stream=nb_read_frames,avg_frame_rate", "-of", "json", str(video)
                ], text=True))["streams"][0]
                num, den = map(int, probe["avg_frame_rate"].split("/"))
                if int(probe["nb_read_frames"]) != len(table) or not np.isclose(num/den, info["fps"]):
                    raise ValueError(f"Video timing/frame mismatch: {video}")
            result = convert_table(table, modality, info, video, tasks[int(ids[0])], idx)
            (staging / f"episode_{idx:06d}.json").write_text(json.dumps(result, ensure_ascii=False))
            frames += len(table)
        if len(episodes) != info["total_episodes"] or frames != info["total_frames"]:
            raise ValueError("Dataset episode/frame totals disagree")
        # The loader recursively discovers *.json; use .report for provenance.
        (staging / "meta").mkdir()
        report = dict(source=str(data_root), embodiment=wuji.EMBODIMENT, episodes=len(episodes),
                      frames=frames, fps=info["fps"], state_dim=72, action_dim=104,
                      video_frames_verified=verify_frames, collection_info=collection)
        (staging / "meta" / "conversion.report").write_text(json.dumps(report, ensure_ascii=False, indent=2))
        staging.rename(out_dir)
    except BaseException:
        shutil.rmtree(staging)
        raise
    return {k: v for k, v in report.items() if k != "collection_info"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--verify-frames", action="store_true")
    args = parser.parse_args()
    print(json.dumps(convert(args.data_root, args.out_dir, args.verify_frames), indent=2))


if __name__ == "__main__":
    main()
