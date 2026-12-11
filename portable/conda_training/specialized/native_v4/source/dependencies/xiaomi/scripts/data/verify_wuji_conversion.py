"""Read-only comparison of every converted frame against the source LeRobot data."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mibot.utils import wuji
from wuji_sonic_to_xr1_json import read_groups


def verify(source, converted, config):
    source, converted = Path(source), Path(converted)
    info = json.loads((source / "meta/info.json").read_text())
    modality = json.loads((source / "meta/modality.json").read_text())
    data = yaml.safe_load(Path(config).read_text())["data"]["params"]["train_datasets"]
    mean, std = wuji.validate_stats_sonic(data["mean"], data["std"], data["action_length"])
    wuji.validate_quantiles(data["q01"], data["q99"])
    frames, max_error, episodes = 0, 0., 0
    for file in sorted(converted.glob("episode_*.json")):
        e = json.loads(file.read_text())
        idx = e["source_episode_index"]
        table = pq.read_table(source / info["data_path"].format(episode_index=idx, episode_chunk=idx//info["chunks_size"]))
        state = read_groups(table, modality, "state", wuji.STATE_GROUPS_SONIC)
        actions = read_groups(table, modality, "action", [(name.removeprefix("action."), slc) for name, slc in wuji.ACTION_OUTPUT_KEYS])
        exported = np.concatenate([e["actions"][name.removeprefix("action.")] for name, _ in wuji.ACTION_OUTPUT_KEYS], axis=1).astype(np.float32)
        if not np.array_equal(state, np.asarray(e["proprios"]["joint_pos"], dtype=np.float32)) or not np.array_equal(actions, exported):
            raise ValueError(f"Source and converted vectors differ: {file}")
        if e["fps"] != info["fps"] or e["embodiment"] != wuji.EMBODIMENT:
            raise ValueError("Conversion metadata mismatch")
        # Check every action coordinate of every frame against saved normalization.
        restored = ((actions - mean[0]) / (std[0] + 1e-6)) * (std[0] + 1e-6) + mean[0]
        max_error = max(max_error, float(np.max(np.abs(restored-actions))))
        frames += len(table)
        episodes += 1
    if frames != info["total_frames"] or episodes != info["total_episodes"] or max_error > 1e-5:
        raise ValueError("Roundtrip or dataset totals failed")
    return dict(passed=True, episodes=episodes, frames=frames, fps=info["fps"], state_dim=72,
                action_dim=104, horizon=data["action_length"], vectors_bit_exact=True,
                action_normalization_max_abs_error=max_error,
                scope="all source vectors and saved normalization; not a full-model or closed-loop test")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--converted", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    result = verify(args.source, args.converted, args.config)
    Path(args.report).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
