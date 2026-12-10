"""Full-dataset FastWAM training using Wan22Trainer and ZeRO-1."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from _native import OUTPUT, lerobot_view, rank_zero, read_config, source_paths, write_json


def main() -> None:
    requested = read_config("FastWAM")
    source = source_paths("fastwam")
    if requested["action_horizon"] != 32:
        raise ValueError("The pinned FastWAM SONIC recipe requires action_horizon=32")
    os.environ["ACCELERATE_USE_DEEPSPEED"] = "true"
    os.environ["ACCELERATE_DEEPSPEED_CONFIG_FILE"] = str(source / "scripts/ds_configs/ds_zero1_config.json")
    os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "true"
    from _native import distributed
    dist = distributed(requested)
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    import torch
    from fastwam.trainer import Wan22Trainer
    from fastwam.utils.config_resolvers import register_default_resolvers
    from fastwam.utils.misc import register_work_dir
    from fastwam.utils.pytorch_utils import set_global_seed
    from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT

    view = OUTPUT / "data-view"

    def prepare():
        info = lerobot_view(Path("/data"), view, fps=50, state_dim=43)
        modality = json.loads((view / "meta/modality.json").read_text())
        start = 0
        for key, width in (("left_leg", 6), ("right_leg", 6), ("waist", 3),
                           ("left_arm", 7), ("left_hand", 7), ("right_arm", 7), ("right_hand", 7)):
            field = modality["state"][key]
            if (field["start"], field["end"], field["original_key"]) != (start, start + width, "observation.state"):
                raise ValueError(f"Prepared FastWAM state order is incorrect at {key}")
            start += width
        for column, width in (("action.motion_token", 64), ("teleop.left_hand_joints", 7), ("teleop.right_hand_joints", 7)):
            if info["features"].get(column, {}).get("shape") != [width]:
                raise ValueError(f"Prepared FastWAM data requires {column} with width {width}")
        # Reject missing prompt embeddings before loading the large foundation.
        tasks = [json.loads(line)["task"] for line in (view / "meta/tasks.jsonl").read_text().splitlines() if line.strip()]
        for task in tasks:
            prompt = DEFAULT_PROMPT.format(task=task)
            digest = hashlib.sha256(prompt.encode()).hexdigest()
            cache = Path("/text-cache") / f"{digest}.t5_len128.wan22ti2v5b.pt"
            if not cache.is_file():
                raise FileNotFoundError(f"Precompute the T5 cache for every task; missing {cache.name}")
        write_json(OUTPUT / "data-identity.json", {
            "source": "/data", "episodes": info["total_episodes"], "frames": info["total_frames"],
            "all_episodes": True, "state_dim": 43, "action_dim": 78,
        })

    rank_zero(dist, prepare)
    register_default_resolvers()
    register_work_dir(OUTPUT)
    set_global_seed(requested["seed"])
    overrides = [
        "task=custom_1cam_1e-4", f"output_dir={OUTPUT}", "wandb.enabled=false",
        "model.model_id=/foundation", "model.tokenizer_model_id=/foundation",
        "model.redirect_common_files=false",
        "model.action_dit_pretrained_path=/action-weights/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt",
        f"max_steps={requested['steps']}", f"batch_size={requested['per_device_batch']}",
        f"gradient_accumulation_steps={requested['gradient_accumulation_steps']}",
        f"learning_rate={requested['learning_rate']}", f"save_every={requested['checkpoint_every']}",
        "+save_training_state=true", "eval_every=0", f"log_every={min(10, requested['steps'])}", "num_workers=4",
        "+persistent_workers=true", "+data.train.optimize_input_pipeline=true",
        "data.train.global_sample_stride=1",
        "+data.train.video_backend=pyav", f"data.train.dataset_dirs=[{view}]",
        "data.train.text_embedding_cache_dir=/text-cache", "data.train.val_set_proportion=0.0",
        f"seed={requested['seed']}", "resume=null",
    ]
    with initialize_config_dir(version_base="1.3", config_dir=str(source / "configs")):
        config = compose(config_name="train", overrides=overrides)
    rank_zero(dist, lambda: OmegaConf.save(config, OUTPUT / "effective-config.yaml"))
    dataset = instantiate(config.data.train)
    if len(dataset) < requested["global_batch"]:
        raise ValueError("The prepared training view has fewer samples than one global batch")
    model = instantiate(config.model, model_dtype=torch.bfloat16,
                        device=f"cuda:{os.environ.get('LOCAL_RANK', '0')}")
    trainer = Wan22Trainer(cfg=config, model=model, train_dataset=dataset, val_dataset=None)
    actual = trainer.accelerator.num_processes * trainer.batch_size * trainer.gradient_accumulation_steps
    if actual != requested["global_batch"]:
        raise ValueError("Native FastWAM accumulated batch differs from the requested batch")
    trainer.train()
    if trainer.global_step != requested["steps"]:
        raise RuntimeError("FastWAM stopped before the requested optimizer step")
    rank_zero(dist, lambda: write_json(OUTPUT / "training.json", {
        "status": "completed", "model": "FastWAM", "optimizer_updates": trainer.global_step,
        "global_batch": actual, "data_sampling": "native resumable epoch sampler, full dataset",
        "checkpoint_directory": str(OUTPUT / "checkpoints"), "resume_supported_by_adapter": False,
    }))


if __name__ == "__main__":
    main()
