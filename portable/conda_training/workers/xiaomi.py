"""Full-dataset Xiaomi SONIC training with native Lightning/DeepSpeed."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys

from _native import OUTPUT, distributed, rank_zero, read_config, source_paths, write_json


def main() -> None:
    requested = read_config("XiaomiXR1")
    original = source_paths("xiaomi")
    if requested["action_horizon"] != 30:
        raise ValueError("The prepared Xiaomi SONIC recipe requires action_horizon=30")
    os.environ.setdefault("MAX_LENGTH", "20000")
    dist = distributed(requested)
    source = OUTPUT / "xiaomi-source"

    def prepare_source():
        # Pin the tokenizer/config location in a private copy. The audited
        # repository snapshot remains untouched and mounted read-only.
        shutil.copytree(original, source)
        changes = []
        for relative in ("mibot/models/VLA/XR1.py", "mibot/data/collate/custom_collate.py"):
            path = source / relative
            text = path.read_text()
            old = '"Qwen/Qwen3-VL-4B-Instruct"'
            if text.count(old) != 1:
                raise ValueError(f"Pinned Qwen path replacement does not match {relative}")
            path.write_text(text.replace(old, '"/qwen"'))
            changes.append({"path": relative, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        write_json(OUTPUT / "source-overlay.json", {"reason": "explicit offline Qwen config/tokenizer", "files": changes})

    rank_zero(dist, prepare_source)
    sys.path.insert(0, str(source))

    import torch
    from lightning import LightningDataModule, Trainer, seed_everything
    from lightning.pytorch.callbacks import Callback, ModelCheckpoint
    from lightning.pytorch.strategies import DeepSpeedStrategy
    from omegaconf import OmegaConf
    from mibot.models import MIMODEL
    from mibot.data.collate.custom_collate import CustomCollate
    from mibot.data.datasets.sonic_json_dataset import SonicJsonDataset

    if Path("/adam").is_dir():
        # Optional ABI-compatible extension from the explicitly bound runtime.
        # Otherwise DeepSpeed uses its normal installed/build-cache path.
        sys.path.insert(0, "/adam")
        import fused_adam
        from deepspeed.ops.op_builder import FusedAdamBuilder
        FusedAdamBuilder.load = lambda self, verbose=True: fused_adam

    def prepare_statistics():
        files = sorted(Path("/data").glob("*.json"))
        if not files:
            raise ValueError("/data must contain prepared SONIC JSON episode files")
        for file in files:
            episode = json.loads(file.read_text())
            if int(episode["num_frames"]) <= 0:
                raise ValueError(f"Empty episode: {file.name}")
            # Native VideoReader consumes paths verbatim. A host-only path
            # must fail here instead of producing a late dataloader error.
            def validate_paths(value):
                if isinstance(value, dict):
                    for key, item in value.items():
                        if key == "path" and isinstance(item, str):
                            path = Path(item)
                            if not path.is_absolute() or not path.is_relative_to("/data") or not path.is_file():
                                raise ValueError(f"Episode video paths must name mounted /data files: {item}")
                        else:
                            validate_paths(item)
                elif isinstance(value, list):
                    for item in value:
                        validate_paths(item)
            validate_paths(episode)
        module_spec = importlib.util.spec_from_file_location("sonic_training_stats", source / "scripts/data/compute_xr1_stats.py")
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        mean, std, q01, q99, frames, episodes = module.accumulate(Path("/data"), requested["action_horizon"])
        write_json(OUTPUT / "normalization.json", {
            "mean": mean.tolist(), "std": std.tolist(), "q01": q01.tolist(), "q99": q99.tolist(),
            "episodes": episodes, "frames": frames,
        })

    rank_zero(dist, prepare_statistics)
    statistics = json.loads((OUTPUT / "normalization.json").read_text())
    seed_everything(requested["seed"], workers=True)

    class FullSonicDataset(SonicJsonDataset):
        def _samples(self):
            # Native _samples() truncates/repeats to max_steps * batch * world.
            # Expose every frame once; the epoch sampler handles long runs.
            return [
                {"file": path, "frame_index": frame}
                for path in self.files
                for frame in range(int(self._read_json(path)["num_frames"]))
            ]

    class StrictCollator(CustomCollate):
        def __call__(self, examples):
            result = super().__call__(examples)
            if result["action"].shape[0] != len(examples):
                raise ValueError("MAX_LENGTH dropped samples from a microbatch; increase MAX_LENGTH")
            return result

    class FullDataModule(LightningDataModule):
        def setup(self, stage=None):
            if not hasattr(self, "dataset"):
                self.dataset = FullSonicDataset({"train_datasets": {
                    "paths": ["/data"], "batch_size": requested["per_device_batch"],
                    "action_length": requested["action_horizon"],
                    **{name: statistics[name] for name in ("mean", "std", "q01", "q99")},
                }})
                if len(self.dataset) != statistics["frames"]:
                    raise ValueError("Dataset indexing and normalization cover different frame counts")
                if len(self.dataset) < requested["global_batch"]:
                    raise ValueError("Training data has fewer frames than one global batch")
                self.collator = StrictCollator()

        def train_dataloader(self):
            sampler = torch.utils.data.DistributedSampler(
                self.dataset, num_replicas=requested["world_size"],
                rank=int(os.environ.get("RANK", "0")), seed=requested["seed"], shuffle=True,
            )
            return torch.utils.data.DataLoader(
                self.dataset, batch_size=requested["per_device_batch"], sampler=sampler,
                collate_fn=self.collator, num_workers=4, persistent_workers=True,
                pin_memory=True, drop_last=True,
            )

    class Health(Callback):
        def on_train_start(self, trainer, module):
            engine = trainer.strategy.model
            actual = (engine.train_batch_size(), engine.train_micro_batch_size_per_gpu(),
                      engine.gradient_accumulation_steps())
            expected = (requested["global_batch"], requested["per_device_batch"],
                        requested["gradient_accumulation_steps"])
            if actual != expected:
                raise ValueError(f"DeepSpeed batch settings {actual} do not match {expected}")

        def on_train_batch_start(self, trainer, module, batch, batch_idx):
            if batch["action"].shape != (requested["per_device_batch"], requested["action_horizon"], 80):
                raise ValueError("Unexpected Xiaomi microbatch action shape")

        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            loss = outputs["loss"] if isinstance(outputs, dict) else outputs
            if loss is not None and not torch.isfinite(loss).all():
                raise FloatingPointError("Non-finite Xiaomi training loss")

    weights = Path("/weights")
    if weights.is_dir():
        weights = weights / "model_states_sonic80.pt"
    if not weights.is_file():
        raise FileNotFoundError("Bind an adapted SONIC-80 checkpoint file or its containing directory as weights")
    model_config = OmegaConf.to_container(OmegaConf.load(source / "configs/model/posttrain_sonic.yaml"), resolve=False)["model"]
    optimizer_config = OmegaConf.to_container(OmegaConf.load(source / "configs/trainer/deepspeed.yaml"), resolve=False)["trainer"]
    model_config["params"]["pretrained"] = str(weights)
    model_config["params"]["optimizer"] = optimizer_config["optimizer"]
    model_config["params"]["scheduler"] = optimizer_config["scheduler"]
    model_config["params"]["scheduler"]["params"].update(
        num_training_steps=requested["steps"], max_lr=requested["learning_rate"],
        min_lr=requested["learning_rate"] / 4,
    )
    # FusedAdam uses lr=1.0 as a multiplier; the native scheduler supplies the
    # requested peak learning rate. Preserve that native convention.
    runner = MIMODEL.build(model_config)
    checkpoint = ModelCheckpoint(
        dirpath=str(OUTPUT / "checkpoints"), filename="step-{step:06d}",
        auto_insert_metric_name=False, save_top_k=-1, save_last=True,
        every_n_train_steps=requested["checkpoint_every"], save_weights_only=False,
    )
    strategy = DeepSpeedStrategy(
        stage=2, logging_batch_size_per_gpu=requested["per_device_batch"],
        allgather_bucket_size=500_000_000, reduce_bucket_size=500_000_000,
    )
    trainer = Trainer(
        accelerator="gpu", devices=requested["world_size"], num_nodes=1,
        strategy=strategy, precision="bf16-mixed", max_steps=requested["steps"],
        accumulate_grad_batches=requested["gradient_accumulation_steps"],
        default_root_dir=str(OUTPUT), callbacks=[checkpoint, Health()],
        logger=False, log_every_n_steps=10, enable_progress_bar=False,
        gradient_clip_val=1.0, gradient_clip_algorithm="norm", use_distributed_sampler=False,
    )
    rank_zero(dist, lambda: write_json(OUTPUT / "effective-config.json", {
        "requested": requested, "model": model_config, "normalization": "normalization.json",
        "all_episodes": statistics["episodes"], "all_frames": statistics["frames"],
        "data_sampling": "every source frame indexed; shuffled distributed epochs",
    }))
    trainer.fit(runner, datamodule=FullDataModule())
    if trainer.global_step != requested["steps"]:
        raise RuntimeError("Xiaomi stopped before the requested optimizer step")
    trainer.save_checkpoint(str(OUTPUT / "checkpoints" / f"final-step-{trainer.global_step:06d}.ckpt"))
    rank_zero(dist, lambda: write_json(OUTPUT / "training.json", {
        "status": "completed", "model": "XiaomiXR1", "optimizer_updates": trainer.global_step,
        "global_batch": requested["global_batch"], "episodes": statistics["episodes"],
        "frames": statistics["frames"], "checkpoint_directory": str(OUTPUT / "checkpoints"),
        "resume_supported_by_adapter": False,
    }))


if __name__ == "__main__":
    main()
