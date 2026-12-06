#!/usr/bin/env python3
"""Compute OpenPI SONIC normalization over every frame without decoding images.

The native G1SonicInputs path casts proprioception and the concatenated action
targets to float32 before normalization. For a 16-step chunk starting at every
frame, we account for each action frame's multiplicity with episode-end clamping
as in LeRobot. This computes exact moments and linear quantiles of that weighted
sample distribution. The stock OpenPI utility uses approximate histogram
quantiles and only processes complete batches.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from prepare_datasets import APARTMENT_GROUPS, GROUPS, PROJECT, SIGNALS
from locomanilab.data.paths import dataset_identity, staged_output
from locomanilab.data.prepare import load_jsonl, parquet_path
from locomanilab.models._recipes import recipe_key

ACTION_HORIZON = 16
STATE = "observation.state"


def action_multiplicities(length, horizon):
    """Count appearances in [start, start + horizon) clipped at episode end."""
    weights = np.minimum(np.arange(1, length + 1, dtype=np.int64), horizon)
    weights[-1] += length * horizon - weights.sum()
    return weights


def read_episode(dataset, info, episode):
    table = pq.read_table(
        parquet_path(dataset, info, episode["episode_index"]),
        columns=list(SIGNALS),
        use_threads=False,
    )
    length = episode["length"]
    vectors = [
        table[name].combine_chunks().flatten().to_numpy().reshape(length, width).astype(np.float32)
        for name, width in SIGNALS.items()
    ]
    return vectors[0], np.concatenate(vectors[1:], axis=1)


def quantiles(values, weights):
    if weights is None:
        return np.quantile(values, [0.01, 0.99])
    order = np.argsort(values)
    counts = np.cumsum(weights[order])
    ranks = np.array([0.01, 0.99]) * (counts[-1] - 1)
    lower = np.floor(ranks).astype(np.int64)
    upper = np.ceil(ranks).astype(np.int64)
    low_values = values[order[np.searchsorted(counts, lower, side="right")]].astype(np.float64)
    high_values = values[order[np.searchsorted(counts, upper, side="right")]].astype(np.float64)
    return low_values + (ranks - lower) * (high_values - low_values)


def statistics(values, weights):
    values64 = values.astype(np.float64)
    if weights is None:
        mean, std = np.mean(values64), np.std(values64)
    else:
        mean = np.average(values64, weights=weights)
        std = np.sqrt(np.average(np.square(values64 - mean), weights=weights))
    q01, q99 = quantiles(values, weights)
    return float(mean), float(std), float(q01), float(q99)


def compute_dataset(dataset, assets_root, workers):
    identity = dataset_identity(dataset)
    name = f"pi05_{dataset.name}"
    destination = assets_root / recipe_key(dataset, name) / name / dataset.name
    info = json.loads((dataset / "meta" / "info.json").read_text())
    episodes = load_jsonl(dataset / "meta" / "episodes.jsonl")
    frame_count = info["total_frames"]
    states = np.empty((SIGNALS[STATE], frame_count), dtype=np.float32)
    actions = np.empty((sum(SIGNALS.values()) - SIGNALS[STATE], frame_count), dtype=np.float32)
    weights = np.empty(frame_count, dtype=np.int64)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        offset = 0
        for state, action in pool.map(read_episode, repeat(dataset), repeat(info), episodes):
            length = len(state)
            segment = slice(offset, offset + length)
            states[:, segment] = state.T
            actions[:, segment] = action.T
            weights[segment] = action_multiplicities(length, ACTION_HORIZON)
            offset += length
        if offset != frame_count or weights.sum() != frame_count * ACTION_HORIZON:
            raise ValueError(f"{dataset}: frame counts are inconsistent")
        norm_stats = {}
        for key, data, sample_weights in (("state", states, None), ("actions", actions, weights)):
            by_dim = list(pool.map(statistics, data, repeat(sample_weights)))
            norm_stats[key] = {
                field: list(values)
                for field, values in zip(("mean", "std", "q01", "q99"), zip(*by_dim))
            }
    with staged_output([dataset], destination) as staging:
        if dataset_identity(dataset) != identity:
            raise ValueError(f"{dataset}: source metadata changed during normalization")
        (staging / "norm_stats.json").write_text(
            json.dumps({"norm_stats": norm_stats}, indent=2, allow_nan=False) + "\n"
        )
        (staging / "locomanilab_dataset.json").write_text(json.dumps(identity, indent=2) + "\n")
    print(f"{destination}: {frame_count} states and {int(weights.sum())} action targets", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, default=PROJECT / "datasets")
    parser.add_argument("--assets", type=Path, default=PROJECT / "artifacts" / "pi05")
    parser.add_argument("--group", choices=GROUPS)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    for group in (args.group,) if args.group else APARTMENT_GROUPS:
        compute_dataset((args.datasets / group).resolve(), args.assets.resolve(), args.workers)


if __name__ == "__main__":
    main()
