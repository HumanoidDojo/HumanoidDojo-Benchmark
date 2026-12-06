"""Multi-GPU XR-1 Stage3 fine-tuning and benchmarking on SONIC data."""

import argparse
import json
import math
import os
import shlex
import signal
import socket
import struct
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent.parent
DATA_ROOT = PROJECT / "Dataset.v1/apartment/50Hz"
DATASET = DATA_ROOT / "H01_box_lift_server_001_011_clean"
MIXED_DATASETS = (
    DATASET,
    DATA_ROOT / "H02_bowl_to_sink_server_head48_clean",
    DATA_ROOT / "H03_frying_pan_to_table_server_retained52_clean",
    DATA_ROOT / "H04_soap_upright_server_success52_clean",
    DATA_ROOT / "H05_server_clean",
    DATA_ROOT / "H06_cup_to_coffee_table_algorithm_augmented_066_20261112",
    DATA_ROOT / "H07_washer_door_open_server_retained50_clean",
    DATA_ROOT / "H08_apple_to_sink_server_retained50_clean",
)
OFFICE_DATA_ROOT = PROJECT / "Dataset.v1/office/50Hz"
OFFICE_DATASETS = tuple(OFFICE_DATA_ROOT / name for name in (
    "O01_tape_to_basket_server_clean",
    "O02_marker_lift_server_clean",
    "O03_eraser_to_whiteboard_server_clean",
    "O04_file_box_to_desk_server_clean",
    "O05_basket_to_meeting_table_clean",
    "O06_chair_to_desk_server_clean",
    "O07_file_box_from_cabinet_server_clean",
    "O08_stapler_from_drawer_server_clean",
    "O09_cushion_to_meeting_chair_server_clean",
    "O10_erase_robot_server_clean",
))
DATASET_GROUPS = {
    "h01": ("H01", (DATASET,)),
    "h01-h08": ("H01_H08", MIXED_DATASETS),
    "h09-h10": (
        "H09_H10",
        (
            DATA_ROOT / "H09_teddy_box_to_desk_server_clean",
            DATA_ROOT / "H10_bottle_trash_pedal_server_clean",
        ),
    ),
    "office-o01-o08": ("office/O01_O08", OFFICE_DATASETS[:8]),
    "office-o09-o10": ("office/O09_O10", OFFICE_DATASETS[8:]),
}
PRETRAINED = ROOT / "XR-1-Stage2"
TOKENIZER = ROOT / "pretrained/paligemma-3b-pt-224"
OUTPUT_ROOT = PROJECT / "alt/XR-1/H01"
PORT = 29671
PROJECTIONS = {
    "stage2_model.state_proj.weight",
    "stage2_model.action_in_proj.weight",
    "stage2_model.action_out_proj.weight",
    "stage2_model.action_out_proj.bias",
}


def event_time():
    return datetime.now(ZoneInfo("Asia/Singapore")).isoformat(timespec="seconds")


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def weight_header(checkpoint):
    with (Path(checkpoint) / "model.safetensors").open("rb") as stream:
        length = struct.unpack("<Q", stream.read(8))[0]
        if length > 16 * 1024**2:
            raise ValueError("Unexpected safetensors header length")
        return {
            key: value
            for key, value in json.loads(stream.read(length)).items()
            if key != "__metadata__"
        }


def cosine_lr_factor(step, total_steps):
    warmup = max(1, round(total_steps * 0.05))
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return 0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2


def reconcile_resume_scheduler(scheduler, optimizer, step, config):
    if scheduler.last_epoch != step:
        raise ValueError(f"Scheduler step {scheduler.last_epoch} differs from checkpoint step {step}")
    saved_lrs = [float(group["lr"]) for group in optimizer.param_groups]
    if config.get("replan_lr_on_resume"):
        factor = cosine_lr_factor(step, config["steps"])
        lrs = [float(base) * factor for base in scheduler.base_lrs]
        if len(lrs) != len(optimizer.param_groups):
            raise ValueError("Resumed optimizer and scheduler parameter groups differ")
        for groups in (optimizer.param_groups, scheduler.optimizer.param_groups):
            for group, lr in zip(groups, lrs, strict=True):
                group["lr"] = lr
        scheduler._last_lr = lrs
    return {
        "checkpoint_step": step, "optimizer_and_rng_restored": True,
        "saved_learning_rates": saved_lrs,
        "effective_learning_rates": [float(group["lr"]) for group in optimizer.param_groups],
        "scheduler_total_steps": config["steps"],
        "scheduler_horizon_extended": bool(config.get("replan_lr_on_resume")),
        "dataloader_cursor_restored": False,
    }


def seed_added_rank(config, rank):
    seed = config.get("resume_rank_seeds", {}).get(str(rank))
    if seed is not None:
        from accelerate.utils import set_seed

        set_seed(seed)
    return seed


def validate_training_checkpoints(output, initial_step, config):
    interval, total = config["save_steps"], config["steps"]
    marks = [*range((initial_step // interval + 1) * interval, total, interval), total]
    records = []
    for step in marks:
        checkpoint = output / f"checkpoint-{step}"
        if json.loads((checkpoint / "progress.json").read_text())["global_step"] != step:
            raise ValueError(f"Incorrect completed checkpoint step in {checkpoint}")
        export = checkpoint / "pretrained_model"
        header = weight_header(export)
        intervals = sorted(value["data_offsets"] for value in header.values())
        end = 0
        for start, stop in intervals:
            if start != end or stop < start:
                raise ValueError(f"Incomplete tensor data in {export}")
            end = stop
        model_file = export / "model.safetensors"
        with model_file.open("rb") as stream:
            header_size, = struct.unpack("<Q", stream.read(8))
        if model_file.stat().st_size != 8 + header_size + end:
            raise ValueError(f"Truncated model file in {export}")
        rng = list(checkpoint.glob("random_states_*.pkl"))
        optimizer = list((checkpoint / "pytorch_model").glob("*optim_states.pt"))
        world_size = len(config.get("gpus", range(8)))
        if len(rng) != world_size or len(optimizer) != world_size or any(p.stat().st_size == 0 for p in (*rng, *optimizer)):
            raise ValueError(f"Missing {world_size}-rank resume state in {checkpoint}")
        records.append({"step": step, "model_bytes": model_file.stat().st_size,
                        "exported_tensors": len(header), "rng_ranks": len(rng),
                        "optimizer_ranks": len(optimizer)})
    return {"status": "passed", "final_step": total, "checkpoints": records}


def build_policy(checkpoint=PRETRAINED, load_weights=True):
    import torch
    from accelerate import init_empty_weights
    from lerobot.common.policies.xr1.configuration_xr1_stage2 import Xr1Stage2Config
    from lerobot.common.policies.xr1.modeling_xr1_stage2 import Xr1Stage2Policy
    from lerobot.configs.types import FeatureType, PolicyFeature
    from safetensors import safe_open
    from transformers import PaliGemmaConfig, PaliGemmaForConditionalGeneration

    from h01_data import ACTION_DIM, IMAGE_KEY, STATE_DIM

    cfg = Xr1Stage2Config(
        stage1_supervised=False,
        stage1_pretrained_path=None,
        stage2_pretrained_path=str(checkpoint),
        n_obs_steps=1,
        n_action_steps=50,
        action_chunk_size=50,
        max_state_dim=STATE_DIM,
        max_action_dim=ACTION_DIM,
        freeze_vision_encoder=False,
        freeze_language_encoder=False,
        train_expert_only=False,
        train_state_proj=True,
        dataset_stats_generate=False,
        input_features={
            "observation.state": PolicyFeature(FeatureType.STATE, (STATE_DIM,)),
            IMAGE_KEY: PolicyFeature(FeatureType.VISUAL, (3, 480, 640)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (ACTION_DIM,))},
    )
    backbone_config = PaliGemmaConfig.from_pretrained(TOKENIZER, local_files_only=True)

    # The complete PaliGemma parameters already exist in XR-1-Stage2. Construct
    # their architecture on meta, then load those parameters, instead of loading
    # another 11GB foundation checkpoint before overwriting it.
    def backbone_from_config(cls, *args, **kwargs):
        return cls(config=backbone_config)

    with (
        init_empty_weights(),
        patch.object(
            PaliGemmaForConditionalGeneration, "from_pretrained", classmethod(backbone_from_config)
        ),
    ):
        policy = Xr1Stage2Policy(cfg)
    # Meta registration can temporarily break parameter identity; restore the
    # backbone's tied input/output embedding before counting or inspecting it.
    policy.stage2_model.paligemma_with_expert.paligemma.tie_weights()
    target = policy.state_dict()
    header = weight_header(checkpoint)
    mapping = {}
    expanded = []
    for name, tensor in target.items():
        source = name
        if source not in header and name.endswith(".model.embed_tokens.weight"):
            source = name.replace(".model.embed_tokens.weight", ".lm_head.weight")
        if source not in header and name.endswith(".lm_head.weight"):
            source = name.replace(".lm_head.weight", ".model.embed_tokens.weight")
        if source not in header:
            raise ValueError(f"Pretrained tensor missing: {name}")
        old_shape, shape = header[source]["shape"], list(tensor.shape)
        if old_shape != shape:
            if (
                name not in PROJECTIONS
                or len(old_shape) != len(shape)
                or any(a > b for a, b in zip(old_shape, shape))
            ):
                raise ValueError(f"Unexpected weight shape: {name}: {old_shape} -> {shape}")
            expanded.append({"name": name, "pretrained_shape": old_shape, "training_shape": shape})
        mapping[name] = source
    ignored = sorted(set(header) - set(mapping.values()))
    permitted = (
        "stage1_model.",
        "stage2_model.latent_queries.",
        "stage2_model.latent_action_queries.",
        "stage2_model.latent_img_queries.",
        "stage2_model.latent_token_out_proj.",
    )
    if any(not name.startswith(permitted) for name in ignored):
        raise ValueError(
            f"Unaccounted pretrained tensors: {[name for name in ignored if not name.startswith(permitted)]}"
        )
    report = {
        "matched_tensors": len(mapping),
        "expanded_projections": expanded,
        "unused_stage1_and_latent_supervision_tensors": len(ignored),
        "stage1_supervised": False,
        "state_dim": STATE_DIM,
        "action_dim": ACTION_DIM,
    }
    if load_weights:
        tensors = {}
        with safe_open(
            str(Path(checkpoint) / "model.safetensors"), framework="pt", device="cpu"
        ) as source:
            for name, original in mapping.items():
                value = source.get_tensor(original)
                if list(value.shape) != list(target[name].shape):
                    enlarged = torch.zeros(target[name].shape, dtype=value.dtype)
                    enlarged[tuple(slice(0, size) for size in value.shape)] = value
                    value = enlarged
                tensors[name] = value
        policy.load_state_dict(tensors, strict=True, assign=True)
        policy.stage2_model.paligemma_with_expert.paligemma.tie_weights()
        policy.requires_grad_(True)
        if any(value.is_meta for value in (*policy.parameters(), *policy.buffers())):
            raise ValueError("An initialized model still has meta tensors")
    report["total_parameters"] = sum(value.numel() for value in policy.parameters())
    report["trainable_parameters"] = sum(
        value.numel() for value in policy.parameters() if value.requires_grad
    )
    if report["total_parameters"] != report["trainable_parameters"]:
        raise ValueError("Full fine-tuning requires every model parameter to be trainable")
    return policy, report


def resources_ready(gpus=range(8), port=PORT):
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    rows = {
        int(parts[0]): [int(x.strip()) for x in parts[1:]]
        for line in raw.splitlines()
        if (parts := line.split(","))
    }
    for gpu in gpus:
        if gpu not in rows:
            raise RuntimeError(f"GPU {gpu} does not exist")
        total, used, utilization = rows[gpu]
        if used > 1024 or utilization > 10 or total - used < 64000:
            raise RuntimeError(
                f"GPU {gpu} is occupied: {used}/{total} MiB, utilization {utilization}%. Release the existing job first."
            )
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", port))


def cpu_validation(dataset, checkpoint=PRETRAINED):
    import torch

    from h01_data import ACTION_DIM, IMAGE_KEY, STATE_DIM

    policy, report = build_policy(checkpoint, load_weights=False)
    vocab_size = policy.stage2_model.paligemma_with_expert.paligemma.config.text_config.vocab_size
    offset = 0
    for source in dataset.sources:
        end = offset + source["frames"]
        first, last = dataset[offset], dataset[end - 1]
        assert not first["action_is_pad"].any()
        assert not last["action_is_pad"][0] and last["action_is_pad"][1:].all()
        for item in (first, last):
            assert item["observation.state"].shape == (STATE_DIM,)
            assert item["action"].shape == (50, ACTION_DIM)
            assert item[IMAGE_KEY].shape == (3, 480, 640)
            assert torch.isfinite(item["observation.state"]).all()
            assert torch.isfinite(item["action"]).all()
            assert item["action_mask"].all()
            tokens = policy.language_tokenizer(item["task"] + "\n", return_tensors="pt")["input_ids"]
            assert tokens.max().item() < vocab_size
        offset = end
    report.update(
        cpu_data_validation="passed",
        actual_video_decode="passed",
        episode_padding="passed",
        tokenizer="passed",
        checkpoint_tensor_shapes="passed",
        gpu_training="not_run",
    )
    return report


def save_checkpoint(acc, model, step, config):
    output = Path(config["output_dir"])
    target = output / f"checkpoint-{step}"
    acc.wait_for_everyone()
    started = time.monotonic()
    if acc.is_main_process:
        print(json.dumps({
            "checkpoint_step": step, "checkpoint_status": "saving", "time": event_time(),
        }), flush=True)
    acc.save_state(str(target))
    acc.wait_for_everyone()
    if acc.is_main_process:
        # ZeRO-2 parameters are views into flattened buffers. Accelerate's
        # model export copies them out before safetensors writes the weights.
        export = target / "pretrained_model"
        acc.save_model(model, export, max_shard_size="20GB")
        acc.unwrap_model(model).config.save_pretrained(export)
        if not (export / "model.safetensors").is_file():
            raise FileNotFoundError(export / "model.safetensors")
        write_json(target / "data_features.json", config["data"])
        write_json(target / "launch_plan.json", config)
        write_json(target / "progress.json", {"global_step": step, "target_steps": config["steps"]})
        latest = output / ".latest.tmp"
        if latest.is_symlink():
            latest.unlink()
        latest.symlink_to(target.name, target_is_directory=True)
        latest.replace(output / "latest")
    acc.wait_for_everyone()
    elapsed = time.monotonic() - started
    if acc.is_main_process:
        print(json.dumps({
            "checkpoint_step": step, "checkpoint_status": "saved",
            "checkpoint_seconds": elapsed, "time": event_time(),
        }), flush=True)
    return elapsed


def train(config):
    # The shared site-packages is added by a .pth file, so its own distutils
    # shim is not run at interpreter startup. DeepSpeed needs it on Python 3.12.
    import setuptools  # noqa: F401
    import torch
    import torch.distributed as dist
    from accelerate import Accelerator, DeepSpeedPlugin
    from accelerate.utils import GradientAccumulationPlugin, set_seed
    from torch.utils.data import DataLoader

    from h01_data import H01Dataset

    world_size = len(config.get("gpus", range(8)))
    if int(os.environ.get("WORLD_SIZE", "1")) != world_size:
        raise RuntimeError(f"This run requires exactly {world_size} torchrun workers")
    micro_batch = config["per_gpu_batch_size"]
    accumulation_steps = config["gradient_accumulation_steps"]
    global_batch = config["effective_batch_size"]
    plugin = DeepSpeedPlugin(
        hf_ds_config={
            "train_batch_size": global_batch,
            "train_micro_batch_size_per_gpu": micro_batch,
            "gradient_accumulation_steps": accumulation_steps,
            "gradient_clipping": 1.0,
            "bf16": {"enabled": True},
            "zero_optimization": {
                "stage": 2,
                "overlap_comm": True,
                "contiguous_gradients": True,
                "ignore_unused_parameters": True,
            },
            "zero_allow_untested_optimizer": True,
        }
    )
    # Keep the configured number of micro-batches even at an epoch boundary.
    accumulation = GradientAccumulationPlugin(
        num_steps=accumulation_steps, sync_with_dataloader=False
    )
    acc = Accelerator(
        gradient_accumulation_plugin=accumulation, mixed_precision="bf16", deepspeed_plugin=plugin
    )
    set_seed(42)
    data_config = config["data"]
    sources = data_config.get("datasets", [data_config])
    dataset = H01Dataset(tuple(source["dataset_path"] for source in sources))
    if config.get("preserve_normalization"):
        dataset.stats = {
            key: {name: torch.tensor(values[name], dtype=torch.float32) for name in ("mean", "std")}
            for key, values in data_config["normalization"].items()
        }
    model_path = (
        Path(config["resume_checkpoint"]) / "pretrained_model"
        if config["resume_checkpoint"]
        else Path(config.get("initial_checkpoint", PRETRAINED))
    )
    model, weight_report = build_policy(model_path)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.get("learning_rate", 1e-4),
        betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: cosine_lr_factor(step, config["steps"])
    )
    loader = DataLoader(
        dataset, batch_size=micro_batch, shuffle=True,
        num_workers=config.get("data_workers", 2), pin_memory=True, persistent_workers=True
    )
    model, optimizer, loader = acc.prepare(model, optimizer, loader)
    # Keep this optimizer-step scheduler out of AcceleratedScheduler, which
    # otherwise advances a custom LambdaLR once per GPU. Its state is still
    # saved/restored with the rest of the run by Accelerate.
    acc.register_for_checkpointing(scheduler)
    step = 0
    if config["resume_checkpoint"]:
        checkpoint = Path(config["resume_checkpoint"])
        acc.load_state(str(checkpoint))
        step = json.loads((checkpoint / "progress.json").read_text())["global_step"]
        seed_added_rank(config, acc.process_index)
        resume_report = reconcile_resume_scheduler(scheduler, optimizer, step, config)
        if config.get("resume_rank_seeds"):
            resume_report["added_ranks_seeded"] = sorted(map(int, config["resume_rank_seeds"]))
    output = Path(config["output_dir"])
    if acc.is_main_process:
        if config["resume_checkpoint"]:
            write_json(output / "resume_state.json", resume_report)
            print(json.dumps({"event": "resume_state_loaded", **resume_report,
                              "time": event_time()}), flush=True)
        write_json(output / "weight_loading.json", weight_report)
        write_json(output / "data_features.json", dataset.metadata())
        print("FULL_FINETUNE " + json.dumps(weight_report), flush=True)
        print(json.dumps({
            "event": "training_started", "step": step, "target_steps": config["steps"],
            "time": event_time(),
        }), flush=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    training_started = time.monotonic()
    window_started = training_started
    loss_sum = 0.0
    micro_steps = 0
    checkpoint_seconds = 0.0
    model.train()
    while step < config["steps"]:
        for batch in loader:
            with acc.accumulate(model):
                loss, _ = model(batch)
                finite = torch.isfinite(loss.detach()).to(dtype=torch.int32)
                if acc.reduce(finite, reduction="sum").item() != acc.num_processes:
                    raise FloatingPointError(f"Non-finite loss at optimizer step {step}")
                acc.backward(loss)
                if acc.sync_gradients:
                    acc.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if acc.sync_gradients and not acc.optimizer_step_was_skipped:
                    scheduler.step()
                optimizer.zero_grad()
                loss_sum += loss.detach().float().item()
                micro_steps += 1
            if not acc.sync_gradients:
                continue
            step += 1
            if step == 10:
                torch.cuda.synchronize()
                window_started = time.monotonic()
            if step % 10 == 0 or step == config["steps"]:
                mean_loss = acc.reduce(
                    torch.tensor(loss_sum / micro_steps, device=acc.device), reduction="mean"
                ).item()
                if acc.is_main_process:
                    print(
                        json.dumps(
                            {
                                "step": step,
                                "loss": mean_loss,
                                "lr": scheduler.get_last_lr()[0],
                                "elapsed_training_seconds": time.monotonic() - training_started,
                                "time": event_time(),
                            }
                        ),
                        flush=True,
                    )
                loss_sum = 0.0
                micro_steps = 0
            if step == config["steps"]:
                torch.cuda.synchronize()
                measured_seconds = time.monotonic() - window_started
                peak_allocated = torch.cuda.max_memory_allocated() / 1024**3
                peak_reserved = torch.cuda.max_memory_reserved() / 1024**3
            if config["save_steps"] and (
                step % config["save_steps"] == 0 or step == config["steps"]
            ):
                checkpoint_seconds += save_checkpoint(acc, model, step, config)
            if step >= config["steps"]:
                break
    if config["smoke_steps"]:
        rank_report = {
            "rank": acc.process_index,
            "physical_gpu": config.get("gpus", list(range(8)))[acc.process_index],
            "completed_optimizer_steps": step,
            "measured_seconds": measured_seconds,
            "peak_allocated_gib": peak_allocated,
            "peak_reserved_gib": peak_reserved,
            "checkpoint_seconds": checkpoint_seconds,
        }
        reports = [None] * acc.num_processes
        dist.all_gather_object(reports, rank_report)
        if acc.is_main_process:
            seconds_per_step = max(row["measured_seconds"] for row in reports) / (step - 10)
            write_json(
                output / "benchmark.json",
                {
                    "completed_optimizer_steps": step,
                    "warmup_optimizer_steps_excluded": 10,
                    "effective_batch_size": global_batch,
                    "per_gpu_batch_size": micro_batch,
                    "gradient_accumulation_steps": accumulation_steps,
                    "seconds_per_optimizer_step": seconds_per_step,
                    "samples_per_second": global_batch / seconds_per_step,
                    "estimated_40000_steps_hours": seconds_per_step * 40000 / 3600,
                    "estimate_excludes": "startup, checkpoint saves and long-run variability",
                    "ranks": reports,
                },
            )
    acc.wait_for_everyone()
    acc.end_training()
    if dist.is_initialized():
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--validate",
        action="store_true",
        help="CPU data, video, tokenizer and meta-model validation; no training",
    )
    parser.add_argument("--smoke-steps", type=int, default=0)
    parser.add_argument("--dataset", choices=tuple(DATASET_GROUPS), default="h01")
    parser.add_argument("--global-batch-size", type=int, help="Effective batch per optimizer step")
    parser.add_argument("--per-gpu-batch-size", type=int, help="Micro-batch per GPU")
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7", help="Comma-separated physical GPU indices")
    parser.add_argument("--master-port", type=int, default=PORT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", type=Path, metavar="RUN_DIR")
    parser.add_argument("--resume-from-checkpoint", type=Path, metavar="CHECKPOINT_DIR",
                        help="Restore full model/optimizer/RNG state into a new run directory")
    parser.add_argument("--steps", type=int, help="Total optimizer steps, including restored steps")
    parser.add_argument(
        "--watch", nargs="?", const="", metavar="RUN_DIR",
        help="Follow the latest training run or the specified directory",
    )
    parser.add_argument("--worker-config", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.chdir(ROOT / "source")  # Official policy resolves ../pretrained/tokenizer relative to cwd.
    if args.worker_config:
        train(json.loads(args.worker_config.read_text()))
        return
    directory, roots = DATASET_GROUPS[args.dataset]
    mixed = len(roots) > 1
    output_root = (OUTPUT_ROOT.parent / directory).resolve()
    if args.watch is not None:
        from xr1_progress import show_progress

        if args.watch:
            run = Path(args.watch).resolve()
        else:
            runs = [
                path.parent for path in output_root.glob("train*/run_status.json")
                if (path.parent / "launch_plan.json").is_file()
            ]
            if not runs:
                parser.error(f"No formal training runs under {output_root}")
            run = max(runs, key=lambda path: (path / "run_status.json").stat().st_mtime_ns)
        if not (run / "run_status.json").is_file():
            parser.error(f"No training status in {run}")
        try:
            show_progress(run)
        except KeyboardInterrupt:
            pass
        return
    if args.smoke_steps and args.smoke_steps <= 10:
        parser.error("--smoke-steps must exceed ten warm-up optimizer steps")
    if args.steps is not None and args.steps <= 0:
        parser.error("--steps must be positive")
    if args.steps is not None and args.smoke_steps:
        parser.error("--steps cannot be combined with --smoke-steps")
    if args.resume and (args.smoke_steps or args.output_dir):
        parser.error("--resume RUN_DIR cannot be combined with --smoke-steps or --output-dir")
    if args.resume_from_checkpoint and (args.resume or args.smoke_steps):
        parser.error("--resume-from-checkpoint cannot be combined with --resume or --smoke-steps")
    from h01_data import H01Dataset

    try:
        gpus = [int(value) for value in args.gpus.split(",")]
    except ValueError:
        parser.error("--gpus requires comma-separated GPU indices")
    if len(gpus) not in (4, 8) or len(set(gpus)) != len(gpus) or any(gpu < 0 for gpu in gpus):
        parser.error("Select four or eight distinct GPUs")
    world_size = len(gpus)
    if not 1024 <= args.master_port <= 65535:
        parser.error("--master-port must be between 1024 and 65535")
    global_batch = args.global_batch_size if args.global_batch_size is not None else (64 if mixed else 32)
    micro_batch = args.per_gpu_batch_size if args.per_gpu_batch_size is not None else (4 if mixed else 1)
    if micro_batch < 1 or global_batch < 1 or global_batch % (world_size * micro_batch):
        parser.error("Global batch size must be a positive multiple of the GPU count times the per-GPU batch size")
    accumulation_steps = global_batch // (world_size * micro_batch)
    dataset = H01Dataset(roots)
    data = dataset.metadata()
    if args.validate:
        validation_checkpoint = (args.resume_from_checkpoint.resolve() / "pretrained_model"
                                 if args.resume_from_checkpoint else PRETRAINED)
        report = cpu_validation(dataset, validation_checkpoint)
        report["data"] = data
        if not mixed:
            write_json(ROOT / "validation_h01.json", report)
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
        return
    label = datetime.now(ZoneInfo("Asia/Singapore")).strftime("%Y%m%d_%H%M%S")
    mode = f"smoke{args.smoke_steps}" if args.smoke_steps else f"train{args.steps or 40000}"
    if mixed:
        mode += f"_batch{global_batch}"
    output = (args.resume or args.output_dir or output_root / f"{mode}_{label}").resolve()
    if not output.is_relative_to(output_root):
        parser.error(f"Run directory must be within {output_root}")
    resume_checkpoint = None
    previous = None
    if args.resume:
        previous = json.loads((output / "launch_plan.json").read_text())
        candidates = sorted(
            (p for p in output.glob("checkpoint-*") if (p / "progress.json").is_file()),
            key=lambda p: json.loads((p / "progress.json").read_text())["global_step"],
        )
        if not candidates:
            parser.error("No complete resumable checkpoint found")
        resume_checkpoint = str(candidates[-1])
    elif output.exists():
        parser.error(f"Output exists: {output}; choose a new directory or explicit --resume")
    if args.resume_from_checkpoint:
        checkpoint = args.resume_from_checkpoint.resolve()
        previous = json.loads((checkpoint / "launch_plan.json").read_text())
        resume_checkpoint = str(checkpoint)
    target_steps = args.smoke_steps or args.steps or (previous["steps"] if previous else 40000)
    initial_step = 0
    resume_rank_seeds = {}
    if resume_checkpoint:
        if (
            previous["smoke_steps"]
            or previous["data"].get("dataset_path") != data.get("dataset_path")
            or previous["data"].get("datasets") != data.get("datasets")
            or previous["effective_batch_size"] != global_batch
        ):
            parser.error("Resume requires matching full datasets and effective batch size")
        checkpoint = Path(resume_checkpoint)
        initial_step = json.loads((checkpoint / "progress.json").read_text())["global_step"]
        if target_steps <= initial_step:
            parser.error("--steps must exceed the restored checkpoint step")
        if (len(list(checkpoint.glob("random_states_*.pkl"))) != world_size
                or len(list((checkpoint / "pytorch_model").glob("*optim_states.pt"))) != world_size):
            parser.error(f"Full resume requires {world_size} optimizer partitions and RNG states; reshard the checkpoint before changing GPU count")
        if not (checkpoint / "custom_checkpoint_0.pkl").is_file():
            parser.error("The checkpoint has no saved optimizer-step scheduler state")
        resharding = checkpoint / "resharding.json"
        if resharding.is_file():
            resume_rank_seeds = json.loads(resharding.read_text()).get("new_rank_seeds", {})
        data["normalization"] = previous["data"]["normalization"]
    source_model = Path(resume_checkpoint) / "pretrained_model" if resume_checkpoint else PRETRAINED
    header = weight_header(source_model)
    config = {
        "model": "X-Humanoid/XR-1-Stage2",
        "stage": "stage3",
        "full_finetune": True,
        "freeze_vision_encoder": False,
        "freeze_language_encoder": False,
        "train_expert_only": False,
        "train_state_proj": True,
        "stage1_supervised": False,
        "gpus": gpus,
        "world_size": world_size,
        "master_port": args.master_port,
        "data": data,
        "steps": target_steps,
        "smoke_steps": args.smoke_steps,
        "save_steps": 0 if (mixed and args.smoke_steps) else (args.smoke_steps or 10000),
        "per_gpu_batch_size": micro_batch,
        "gradient_accumulation_steps": accumulation_steps,
        "effective_batch_size": global_batch,
        "data_workers": 4 if mixed else 2,
        "bf16": True,
        "deepspeed_zero_stage": 2,
        "learning_rate": previous.get("learning_rate", 1e-4) if previous else 1e-4,
        "output_dir": str(output),
        "initial_checkpoint": str(source_model),
        "resume_checkpoint": resume_checkpoint,
        "initial_step": initial_step,
        "resume_rank_seeds": resume_rank_seeds,
        "preserve_normalization": bool(resume_checkpoint),
        "replan_lr_on_resume": bool(previous and target_steps != previous["steps"]),
        "previous_target_steps": previous["steps"] if previous else None,
        "source_checkpoint_tensors": len(header),
    }
    command = [
        sys.executable,
        "-B",
        "-m",
        "torch.distributed.run",
        "--nnodes=1",
        f"--nproc_per_node={world_size}",
        "--master_addr=127.0.0.1",
        f"--master_port={args.master_port}",
        str(Path(__file__).resolve()),
        "--worker-config",
        str(output / "launch_plan.json"),
    ]
    config["command"] = command
    print(
        json.dumps({key: value for key, value in config.items() if key != "data"}, indent=2),
        flush=True,
    )
    print(
        "DATA "
        + json.dumps(
            {key: value for key, value in config["data"].items() if key != "normalization"}
        ),
        flush=True,
    )
    print("COMMAND " + shlex.join(command), flush=True)
    if args.dry_run:
        return
    resources_ready(gpus, args.master_port)
    output.mkdir(parents=True, exist_ok=bool(args.resume))
    write_json(output / "launch_plan.json", config)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(gpu) for gpu in gpus)
    child = None
    code = 1
    initial_step = (
        json.loads((Path(resume_checkpoint) / "progress.json").read_text())["global_step"]
        if resume_checkpoint else 0
    )
    status = {
        "status": "starting", "output_dir": str(output), "launcher_pid": os.getpid(),
        "hostname": socket.gethostname(), "started_at": event_time(), "initial_step": initial_step,
    }

    def interrupted(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    try:
        with (output / "train.log").open("a" if args.resume else "w") as log:
            log_offset = log.tell()
            child = subprocess.Popen(
                command,
                cwd=ROOT / "source",
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            status.update(status="running", torchrun_pid=child.pid, log_offset=log_offset)
            write_json(output / "run_status.json", status)
            print(f"Training log: {output / 'train.log'}", flush=True)
            if sys.stderr.isatty():
                try:
                    from xr1_progress import show_progress

                    show_progress(output, child=child)
                except (OSError, ValueError) as error:
                    print(f"Terminal progress unavailable: {error}", file=sys.stderr, flush=True)
            code = child.wait()
    except KeyboardInterrupt:
        code = 130
    except OSError as error:
        status["error"] = str(error)
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
    if code == 0 and config["save_steps"]:
        try:
            validation = validate_training_checkpoints(output, initial_step, config)
            write_json(output / "completion_validation.json", validation)
        except (OSError, ValueError, KeyError) as error:
            code = 1
            status["error"] = f"Checkpoint validation failed: {error}"
    outcome = "completed" if code == 0 else ("stopped" if code == 130 else "failed")
    status.update(status=outcome, exit_code=code, ended_at=event_time())
    write_json(output / "run_status.json", status)
    if outcome == "stopped":
        print(f"Training stopped; see {output / 'train.log'}", file=sys.stderr)
    elif code:
        print(f"Training failed; see {output / 'train.log'}", file=sys.stderr)
    elif args.smoke_steps:
        print((output / "benchmark.json").read_text(), flush=True)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
