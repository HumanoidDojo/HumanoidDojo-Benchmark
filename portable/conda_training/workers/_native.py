"""Private helpers for the full-dataset native training workers."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import sys


REPO = Path(__file__).resolve().parents[3]
OUTPUT = Path("/output")


def read_config(model: str) -> dict:
    config = json.loads((OUTPUT / "train-config.json").read_text())
    if config["model"] != model:
        raise ValueError(f"Expected {model}, received {config['model']}")
    if config.get("resume") or config.get("resume_checkpoint"):
        raise ValueError("This adapter supports new training runs only; resume is not implemented")
    for key in ("steps", "world_size", "per_device_batch", "gradient_accumulation_steps",
                "global_batch", "checkpoint_every", "action_horizon"):
        if isinstance(config[key], bool) or not isinstance(config[key], int) or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    batch = (config["world_size"] * config["per_device_batch"]
             * config["gradient_accumulation_steps"])
    if batch != config["global_batch"]:
        raise ValueError("global_batch must equal world_size × per_device_batch × accumulation")
    if int(os.environ.get("WORLD_SIZE", "1")) != config["world_size"]:
        raise ValueError("Launch all worker processes with torchrun and the configured world_size")
    if isinstance(config["seed"], bool) or not isinstance(config["seed"], int) or not 0 <= config["seed"] < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if isinstance(config["learning_rate"], bool) or not math.isfinite(float(config["learning_rate"])) or float(config["learning_rate"]) <= 0:
        raise ValueError("learning_rate must be finite and positive")
    return config


def source_paths(model: str) -> Path:
    source = REPO / "portable/native/sources" / f"{model}-source"
    if not source.is_dir():
        raise FileNotFoundError(source)
    # The launcher may bind explicitly configured dependency overlays. No host
    # site-packages or editable-checkout fallback is searched here.
    paths = [source / "src", source]
    paths.extend(p for p in (Path("/packages"), Path("/packages-base")) if p.is_dir())
    sys.path[:0] = [str(p) for p in paths if p.is_dir()]
    return source


def distributed(config: dict):
    import torch
    import torch.distributed as dist

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for model training")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    if config["world_size"] > 1 and not dist.is_initialized():
        dist.init_process_group("nccl")
    return dist


def rank_zero(dist, function):
    """Propagate preparation failures instead of leaving other ranks waiting."""
    result = [None]
    rank = dist.get_rank() if dist.is_initialized() else 0
    if rank == 0:
        try:
            function()
        except Exception as error:
            result[0] = f"{type(error).__name__}: {error}"
    if dist.is_initialized():
        dist.broadcast_object_list(result, src=0)
    if result[0] is not None:
        raise RuntimeError(result[0])


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def lerobot_view(source: Path, destination: Path, *, fps: int, state_dim: int | tuple[int, ...]) -> dict:
    """Copy writable metadata only; all trajectories/videos stay read-only."""
    for relative in ("meta/info.json", "meta/modality.json", "meta/tasks.jsonl",
                     "meta/episodes.jsonl", "data", "videos"):
        if not (source / relative).exists():
            raise FileNotFoundError(f"Prepared native LeRobot view is missing {relative}")
    info = json.loads((source / "meta/info.json").read_text())
    dimensions = (state_dim,) if isinstance(state_dim, int) else state_dim
    if info["fps"] != fps or info["features"]["observation.state"]["shape"] not in [[dim] for dim in dimensions]:
        raise ValueError(f"Expected a prepared {fps} Hz / {state_dim}-D state native view")
    if int(info["total_episodes"]) <= 0:
        raise ValueError("Dataset contains no episodes")
    episodes = [json.loads(line) for line in (source / "meta/episodes.jsonl").read_text().splitlines() if line.strip()]
    if len(episodes) != int(info["total_episodes"]):
        raise ValueError("Episode metadata does not cover the declared full dataset")
    if len({episode["episode_index"] for episode in episodes}) != len(episodes):
        raise ValueError("Episode metadata contains duplicate episode indices")
    for episode in episodes:
        index = episode["episode_index"]
        relative = info["data_path"].format(episode_index=index,
                                            episode_chunk=index // int(info.get("chunks_size", 1000)))
        if not (source / relative).is_file():
            raise FileNotFoundError(f"Missing declared episode parquet: {relative}")
    destination.mkdir()
    shutil.copytree(source / "meta", destination / "meta")
    for child in source.iterdir():
        if child.name != "meta":
            (destination / child.name).symlink_to(child, target_is_directory=child.is_dir())
    return info
