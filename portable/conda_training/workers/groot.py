"""Full-dataset GR00T N1.7 SONIC training using the pinned native trainer."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil

from _native import OUTPUT, distributed, lerobot_view, rank_zero, read_config, source_paths, write_json


def prepare_data_view(source: Path, view: Path) -> dict:
    """Validate semantic mappings and discard only the private statistics caches."""
    info = lerobot_view(source, view, fps=50, state_dim=(43, 46))
    modality = json.loads((view / "meta/modality.json").read_text())
    features = info["features"]
    state_width = features["observation.state"]["shape"][0]

    def field(modality_name, name, width):
        entry = modality[modality_name][name]
        key = entry.get("original_key", "observation.state" if modality_name == "state" else "action")
        start, end = entry["start"], entry["end"]
        shape = features.get(key, {}).get("shape", [])
        if (not isinstance(start, int) or not isinstance(end, int) or start < 0
                or end - start != width or len(shape) != 1 or end > shape[0]):
            raise ValueError(f"Invalid GR00T {modality_name}.{name} mapping")
        if "float" not in features[key].get("dtype", ""):
            raise ValueError(f"GR00T statistics require a floating-point feature: {key}")
        return key, set(range(start, end))

    occupied = set()
    for name, width in (("left_leg", 6), ("right_leg", 6), ("waist", 3),
                        ("left_arm", 7), ("right_arm", 7), ("left_hand", 7), ("right_hand", 7)):
        key, indices = field("state", name, width)
        if key != "observation.state" or occupied.intersection(indices):
            raise ValueError(f"Overlapping or non-native joint mapping: {name}")
        occupied.update(indices)
    if occupied != set(range(43)):
        raise ValueError("GR00T joint mappings must cover all 43 joint state values exactly once")
    key, gravity = field("state", "projected_gravity", 3)
    if state_width == 43:
        valid_gravity = key != "observation.state" and features[key]["shape"] == [3] and gravity == {0, 1, 2}
    else:
        valid_gravity = key == "observation.state" and gravity == {43, 44, 45}
    if not valid_gravity:
        raise ValueError("Projected gravity must be a separate 3-D feature for state43 or state[43:46] for state46")
    action_indices = {}
    for name, width in (("motion_token", 64), ("left_hand_joints", 7), ("right_hand_joints", 7)):
        key, indices = field("action", name, width)
        seen = action_indices.setdefault(key, set())
        if seen.intersection(indices):
            raise ValueError(f"Overlapping GR00T action mapping: {name}")
        seen.update(indices)
    if "ego_view" not in modality.get("video", {}) or "human.task_description" not in modality.get("annotation", {}):
        raise ValueError("GR00T SONIC requires video.ego_view and annotation.human.task_description")

    # The pinned statistics implementation scans data/*/*.parquet. Do not let
    # undeclared trajectories contribute to normalization, or miss a declared one.
    episodes = [json.loads(line) for line in (view / "meta/episodes.jsonl").read_text().splitlines() if line.strip()]
    declared = {source / info["data_path"].format(episode_index=episode["episode_index"],
                episode_chunk=episode["episode_index"] // int(info.get("chunks_size", 1000))) for episode in episodes}
    if set(source.glob("data/*/*.parquet")) != declared:
        raise ValueError("Native GR00T statistics parquet scan must exactly match all declared episodes")
    # Native fingerprints encode schemas rather than episode contents. Always
    # rebuild these known caches in the metadata copy for the requested dataset.
    for name in ("stats.json", "relative_stats.json"):
        (view / "meta" / name).unlink(missing_ok=True)
    return info


def main() -> None:
    requested = read_config("GR00T")
    source_paths("groot")
    if requested["action_horizon"] != 40:
        raise ValueError("This SONIC recipe uses a 40-frame physical action horizon")
    dist = distributed(requested)

    from gr00t.configs.base_config import get_default_config
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
    from gr00t.data.stats import generate_stats
    from gr00t.experiment import experiment
    from gr00t.experiment.trainer import Gr00tTrainer
    import torch

    class CheckedTrainer(Gr00tTrainer):
        def compute_loss(self, *args, **kwargs):
            result = super().compute_loss(*args, **kwargs)
            loss = result[0] if isinstance(result, tuple) else result
            if not torch.isfinite(loss).all():
                raise FloatingPointError("Non-finite GR00T training loss")
            return result

        def train(self, *args, **kwargs):
            result = super().train(*args, **kwargs)
            if self.state.global_step != requested["steps"]:
                raise RuntimeError("GR00T stopped before the requested optimizer step")
            if self.is_world_process_zero():
                self.state.save_to_json(str(OUTPUT / "trainer-state.json"))
            return result

    # Use the native pipeline/loop; add only a completion check and receipt.
    experiment.Gr00tTrainer = CheckedTrainer

    view = OUTPUT / "data-view"
    base = OUTPUT / "base-model"

    def prepare():
        info = prepare_data_view(Path("/data"), view)
        # Stats may be written by the native pipeline; never write to /data.
        generate_stats(view)
        base.mkdir()
        weights = Path("/weights")
        if not (weights / "config.json").is_file() or not list(weights.glob("*.safetensors")):
            raise ValueError("/weights must contain a complete GR00T N1.7 Hugging Face checkpoint")
        for child in weights.iterdir():
            if child.is_dir():
                continue
            if child.suffix == ".safetensors":
                (base / child.name).symlink_to(child)
            else:
                shutil.copy2(child, base / child.name)
        architecture = json.loads((base / "config.json").read_text())
        architecture.update(model_name="/cosmos", action_horizon=requested["action_horizon"])
        write_json(base / "config.json", architecture)
        write_json(OUTPUT / "data-identity.json", {
            "episodes": info["total_episodes"], "frames": info["total_frames"],
            "source": "/data", "all_episodes": True, "state_dim": 46, "action_dim": 78,
            "stored_joint_state_dim": info["features"]["observation.state"]["shape"][0],
            "statistics": "regenerated from all declared episode parquets",
        })

    rank_zero(dist, prepare)
    config = get_default_config().load_dict({"data": {"download_cache": False, "datasets": [
        {"dataset_paths": [str(view)], "mix_ratio": 1.0, "embodiment_tag": "unitree_g1_sonic"}
    ]}})
    config.load_config_path = None
    model = config.model
    model.model_name = "/cosmos"
    model.tune_llm = model.tune_visual = model.tune_projector = True
    model.tune_diffusion_model = model.tune_vlln = True
    model.load_bf16 = False
    model.backbone_trainable_params_fp32 = True
    model.action_horizon = requested["action_horizon"]
    model.max_state_dim = model.max_action_dim = 132
    config.data.modality_configs = {"unitree_g1_sonic": copy.deepcopy(MODALITY_CONFIGS["unitree_g1_sonic"])}
    config.data.seed = requested["seed"]
    config.data.episode_sampling_rate = 1.0
    config.data.override_pretraining_statistics = True
    config.data.shard_size = 1024
    training = config.training
    training.output_dir = str(OUTPUT / "train")
    training.start_from_checkpoint = str(base)
    training.num_gpus = requested["world_size"]
    # Native GR00T global_batch_size is BEFORE accumulation.
    training.global_batch_size = requested["world_size"] * requested["per_device_batch"]
    training.gradient_accumulation_steps = requested["gradient_accumulation_steps"]
    training.max_steps = requested["steps"]
    training.learning_rate = requested["learning_rate"]
    training.save_steps = requested["checkpoint_every"]
    training.save_total_limit = 2
    training.save_only_model = False
    training.save_vl_model = True
    training.resume_from_checkpoint = False
    training.use_wandb = False
    training.transformers_local_files_only = True
    training.transformers_trust_remote_code = False
    training.optim = "adamw_torch"
    training.gradient_checkpointing = True
    training.dataloader_num_workers = 4
    if training.accumulated_batch_size != requested["global_batch"]:
        raise ValueError("Native GR00T accumulated batch differs from the requested batch")
    rank_zero(dist, lambda: config.save(OUTPUT / "effective-config.yaml"))
    experiment.run(config)
    rank_zero(dist, lambda: write_json(OUTPUT / "training.json", {
        "status": "completed", "model": "GR00T", "optimizer_updates": requested["steps"],
        "global_batch": requested["global_batch"], "data_sampling": "native full dataset",
        "checkpoint_directory": str(OUTPUT / "train"), "resume_supported_by_adapter": False,
    }))


if __name__ == "__main__":
    main()
