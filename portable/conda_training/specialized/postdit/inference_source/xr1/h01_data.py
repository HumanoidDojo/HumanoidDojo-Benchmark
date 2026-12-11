"""Four-task 30/50 Hz SONIC/Wuji adapter: 72 state and 104 action dimensions."""

import json
from bisect import bisect_right
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

STATE_PARTS = (
    "left_leg",
    "right_leg",
    "waist",
    "left_arm",
    "right_arm",
    "left_hand",
    "right_hand",
    "projected_gravity",
)
ACTION_PARTS = ("motion_token", "left_hand_joints", "right_hand_joints")
STATE_DIM = 72
ACTION_DIM = 104
IMAGE_KEY = "observation.images.image_0"


def column_array(column):
    if pa.types.is_fixed_size_list(column.type):
        column = column.combine_chunks()
        flat = column.flatten()
        if column.null_count or flat.null_count:
            raise ValueError(f"Null values in {column.type} column")
        return flat.to_numpy().reshape(len(column), column.type.list_size)
    return np.asarray(column.to_pylist())


class H01Dataset(Dataset):
    def __init__(self, root, horizon=30, tactile=False, contract=None):
        self.fps=None
        self.use_tactile=tactile
        self.contract=json.loads(Path(contract).read_text()) if tactile else None
        self._tactile_cache=OrderedDict()
        roots = (root,) if isinstance(root, (str, Path)) else tuple(root)
        if not roots:
            raise ValueError("At least one SONIC dataset is required")
        self.horizon = horizon
        self.episodes = []
        self.ends = []
        self.sources = []
        self.joint_names = None
        self._decoders = OrderedDict()
        for root in roots:
            self._load_source(Path(root))
        self.stats = {}
        for key in ("state", "action"):
            values = torch.cat([episode[key] for episode in self.episodes]).double()
            self.stats[key] = {
                "mean": values.mean(0).float(),
                "std": values.std(0, correction=0).clamp_min(1e-6).float(),
            }

    def _load_source(self, root):
        info = json.loads((root / "meta/info.json").read_text())
        if self.fps is None:self.fps=info["fps"]
        elif self.fps != info["fps"]:raise ValueError("Mixed frame rates are not allowed")
        modality = json.loads((root / "meta/modality.json").read_text())
        tasks = {row["task_index"]: row["task"] for row in self._lines(root, "tasks")}
        if info["fps"] not in (30,50) or info["codebase_version"] != "v2.1":
            raise ValueError(f"{root} must be LeRobot v2.1 at 30 or 50 Hz")
        if not info["total_frames"] or not info["total_episodes"]:
            raise ValueError(f"No samples in {root}")
        names = [f"body_{i}" for i in range(29)] + [f"{hand}_finger{f}_joint{j}" for hand in ("left","right") for f in range(1,6) for j in range(1,5)] + ["gravity_x","gravity_y","gravity_z"]
        if self.use_tactile and self.contract["fps"] != info["fps"]:raise ValueError("Contract/data fps mismatch")
        ordered_names = []
        for part in STATE_PARTS[:-1]:
            field = modality["state"][part]
            ordered_names.extend(names[field["start"]:field["end"]])
        if len(ordered_names) != STATE_DIM - 3 or len(set(ordered_names)) != len(ordered_names):
            raise ValueError(f"Unexpected state joint names in {root}")
        if self.joint_names is None:
            self.joint_names = ordered_names
        elif self.joint_names != ordered_names:
            raise ValueError(f"State joint order differs across datasets: {root}")
        sources = {"task_index", "frame_index"}
        for name in STATE_PARTS:
            sources.add(modality["state"][name].get("original_key", "observation.state"))
        for name in ACTION_PARTS:
            sources.add(modality["action"][name]["original_key"])
        frame_offset = self.ends[-1] if self.ends else 0
        episode_offset = len(self.episodes)
        count = 0
        for episode in self._lines(root, "episodes"):
            index = episode["episode_index"]
            fields = {
                "episode_index": index,
                "episode_chunk": index // info["chunks_size"],
                "video_key": "observation.images.ego_view",
            }
            data = root / info["data_path"].format(**fields)
            video = root / info["video_path"].format(**fields)
            if not video.is_file() or video.stat().st_size == 0:
                raise FileNotFoundError(video)
            table = pq.read_table(data, columns=sorted(sources))
            arrays = {key: column_array(table[key]) for key in sources}

            def vector(kind, name, default):
                definition = modality[kind][name]
                return arrays[definition.get("original_key", default)][
                    :, definition["start"] : definition["end"]
                ]

            state = np.concatenate(
                [vector("state", name, "observation.state") for name in STATE_PARTS], axis=1
            ).astype(np.float32)
            action = np.concatenate(
                [vector("action", name, "action") for name in ACTION_PARTS], axis=1
            ).astype(np.float32)
            if state.shape != (episode["length"], STATE_DIM) or action.shape != (
                episode["length"],
                ACTION_DIM,
            ):
                raise ValueError(
                    f"Unexpected state/action dimensions in {data}: {state.shape}, {action.shape}"
                )
            if not np.isfinite(state).all() or not np.isfinite(action).all():
                raise ValueError(f"Non-finite state/action in {data}")
            if not np.array_equal(arrays["frame_index"], np.arange(len(state))):
                raise ValueError(f"Non-contiguous frame indices in {data}")
            try:
                prompts = [tasks[task] for task in arrays["task_index"].tolist()]
            except KeyError as error:
                raise ValueError(f"Unknown task index {error} in {data}") from error
            self.episodes.append(
                {
                    "state": torch.from_numpy(state),
                    "action": torch.from_numpy(action),
                    "tasks": prompts,
                    "video": str(video),
                    "episode_index": index,
                    "tactile_parquet": str(data),
                }
            )
            count += len(state)
            self.ends.append(frame_offset + count)
        episodes = len(self.episodes) - episode_offset
        if count != info["total_frames"] or episodes != info["total_episodes"]:
            raise ValueError(f"Episode/frame counts disagree with {root}/meta/info.json")
        self.sources.append({"dataset_path": str(root), "episodes": episodes, "frames": count})

    @staticmethod
    def _lines(root, name):
        return [
            json.loads(line)
            for line in (root / f"meta/{name}.jsonl").read_text().splitlines()
            if line.strip()
        ]

    def __len__(self):
        return self.ends[-1]

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_decoders"] = OrderedDict()
        return state

    def normalized_vectors(self, index):
        episode_index = bisect_right(self.ends, index)
        frame_index = index - (self.ends[episode_index - 1] if episode_index else 0)
        episode = self.episodes[episode_index]
        indices = torch.arange(frame_index, frame_index + self.horizon)
        padding = indices >= len(episode["state"])
        actions = episode["action"][indices.clamp_max(len(episode["state"]) - 1)]
        state = (episode["state"][frame_index] - self.stats["state"]["mean"]) / self.stats["state"][
            "std"
        ]
        actions = (actions - self.stats["action"]["mean"]) / self.stats["action"]["std"]
        return episode_index, frame_index, state, actions, padding

    def __getitem__(self, index):
        from torchcodec.decoders import VideoDecoder

        episode_index, frame_index, state, actions, padding = self.normalized_vectors(index)
        if episode_index not in self._decoders:
            if len(self._decoders) >= 2:
                self._decoders.popitem(last=False)
            self._decoders[episode_index] = VideoDecoder(
                self.episodes[episode_index]["video"], device="cpu", num_ffmpeg_threads=1
            )
        self._decoders.move_to_end(episode_index)
        image = self._decoders[episode_index][frame_index].float() / 255
        task = self.episodes[episode_index]["tasks"][frame_index]
        result = {
            "observation.state": state,
            IMAGE_KEY: image,
            "task": task,
            "action": actions,
            "action_mask": torch.ones_like(actions, dtype=torch.bool),
            "action_is_pad": padding,
        }

        if self.use_tactile:
            if episode_index not in self._tactile_cache:
                if len(self._tactile_cache)>=2:self._tactile_cache.popitem(last=False)
                table=pq.read_table(self.episodes[episode_index]['tactile_parquet'],columns=['observation.tactile.tacmap'])
                self._tactile_cache[episode_index]=column_array(table['observation.tactile.tacmap']).astype(np.float32).reshape(-1,2,1,24,32)
            raw=self._tactile_cache[episode_index][frame_index]
            valid=np.asarray(self.contract['valid_mask'],bool)
            if raw.dtype!=np.float32 or not np.isfinite(raw).all() or (raw<0).any() or (raw>1).any() or (raw[:,0][~valid]!=0).any():raise ValueError('Invalid normalized TacMap')
            result['tactile']=torch.from_numpy(raw.copy())
            result['tactile_present']=torch.ones(2,dtype=torch.bool)
        return result

    def metadata(self):
        source_metadata = (
            {"dataset_path": self.sources[0]["dataset_path"]}
            if len(self.sources) == 1
            else {"datasets": self.sources, "sampling": "uniform_over_frames"}
        )
        return {
            **source_metadata,
            "fps": self.fps,
            "episodes": len(self.episodes),
            "frames": len(self),
            "state_dim": STATE_DIM,
            "action_dim": ACTION_DIM,
            "state_order": list(STATE_PARTS),
            "state_joint_names": list(self.joint_names),
            "action_order": list(ACTION_PARTS),
            "action_dimensions": [64, 20, 20],
            "action_horizon": self.horizon,
            "camera_mapping": {"observation.images.ego_view": IMAGE_KEY},
            "normalization": {
                key: {name: value.tolist() for name, value in stats.items()}
                for key, stats in self.stats.items()
            },
        }
