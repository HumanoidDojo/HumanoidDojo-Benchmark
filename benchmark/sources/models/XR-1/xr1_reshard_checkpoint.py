"""Repartition rigid XR-1 ZeRO-2 checkpoints without resetting Adam state."""

import argparse
from collections import OrderedDict
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil

from h01_training import event_time, weight_header, write_json


def partition_vector(parts, start, length, padded_length=None):
    import torch

    result = torch.zeros(padded_length if padded_length is not None else length,
                         dtype=parts[0].dtype)
    cursor = 0
    for part in parts:
        lo, hi = max(start, cursor), min(start + length, cursor + part.numel())
        if hi > lo:
            result[lo - start:hi - start].copy_(part[lo - cursor:hi - cursor])
        cursor += part.numel()
    if start < 0 or length < 0 or (length and start + length > cursor):
        raise ValueError("Partition exceeds source tensor bounds")
    return result


def assert_partition_equal(tensor, parts, start, length):
    import torch

    cursor = 0
    for part in parts:
        lo, hi = max(start, cursor), min(start + length, cursor + part.numel())
        for offset in range(lo, hi, 8 * 1024**2):
            stop = min(offset + 8 * 1024**2, hi)
            if not torch.equal(tensor[offset - start:stop - start], part[offset - cursor:stop - cursor]):
                raise ValueError("Repartitioned optimizer tensor differs from source")
        cursor += part.numel()
    if tensor.numel() > length and tensor[length:].count_nonzero().item():
        raise ValueError("Optimizer alignment padding must be zero")


def reshard(source, destination, world_size=4):
    import setuptools  # noqa: F401
    import torch

    if torch.cuda.is_initialized():
        raise RuntimeError("Checkpoint conversion must stay on CPU")
    torch.set_num_threads(4)
    source, destination = Path(source).resolve(), Path(destination).resolve()
    progress = json.loads((source / "progress.json").read_text())
    step = progress["global_step"]
    if destination.exists():
        report = json.loads((destination / "resharding.json").read_text())
        if report.get("status") != "passed" or report["source_checkpoint"] != str(source) or report["target_world_size"] != world_size:
            raise ValueError("Existing conversion does not match the requested checkpoint")
        return report
    original = source / "pytorch_model"
    files = sorted(original.glob("bf16_zero_pp_rank_*_mp_rank_00_optim_states.pt"))
    old_world = len(files)
    if (old_world, world_size) not in {(8, 4), (4, 8)}:
        raise ValueError("This converter supports four-to-eight and eight-to-four GPU transitions")
    if len(list(source.glob("random_states_*.pkl"))) != old_world:
        raise ValueError("Source RNG states are incomplete")
    load = lambda path: torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    states = [load(original / f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt")
              for rank in range(old_world)]
    opts = [state["optimizer_state_dict"] for state in states]
    model = load(original / "mp_rank_00_model_states.pt")
    if model["dp_world_size"] != old_world or model["mp_world_size"] != 1 or model["global_steps"] != step:
        raise ValueError("Unexpected source parallelism or global step")
    shapes = model["param_shapes"]
    groups = opts[0]["base_optimizer_state"]["param_groups"]
    group_sizes = [sum(shape.numel() for shape in group.values()) for group in shapes]
    for opt in opts:
        if opt["zero_stage"] != 2 or opt["partition_count"] != [old_world] * len(groups):
            raise ValueError("Expected matching ZeRO-2 partitions")
        if opt["base_optimizer_state"]["param_groups"] != groups:
            raise ValueError("Optimizer hyperparameters differ across source ranks")
    fp32_parts, moment_parts, scalars = [], [], []
    for group_id, group in enumerate(groups):
        if len(group["params"]) != 1:
            raise ValueError("Expected one flattened parameter per optimizer group")
        key = group["params"][0]
        masters = [opt["single_partition_of_fp32_groups"][group_id] for opt in opts]
        if sum(t.numel() for t in masters) != group_sizes[group_id]:
            raise ValueError("Source FP32 master parameters do not cover the complete model")
        old_size = math.ceil(group_sizes[group_id] / (2 * old_world)) * 2
        for rank, opt in enumerate(opts):
            expected, offset = {}, 0
            for name, shape in shapes[group_id].items():
                lo, hi = max(rank * old_size, offset), min((rank + 1) * old_size, offset + shape.numel())
                if hi > lo:
                    expected[name] = (hi - lo, lo - rank * old_size)
                offset += shape.numel()
            actual = {name: (address.numel, address.start)
                      for name, address in opt["param_slice_mappings"][group_id].items()}
            if actual != expected:
                raise ValueError("Source parameter order differs from model checkpoint shapes")
        fp32_parts.append(masters)
        per_rank = [opt["base_optimizer_state"]["state"][key] for opt in opts]
        moments, scalar = {}, {}
        for name, value in per_rank[0].items():
            if torch.is_tensor(value) and value.numel() > 1:
                parts = [entry[name][:master.numel()] for entry, master in zip(per_rank, masters, strict=True)]
                if any(entry[name].numel() != master.numel() + opt["group_paddings"][group_id]
                       for entry, master, opt in zip(per_rank, masters, opts, strict=True)):
                    raise ValueError("Optimizer moments and master partitions differ in length")
                moments[name] = parts
            else:
                for entry in per_rank[1:]:
                    same = torch.equal(value, entry[name]) if torch.is_tensor(value) else value == entry[name]
                    if not same:
                        raise ValueError(f"Optimizer scalar {name} differs across ranks")
                scalar[name] = value.clone() if torch.is_tensor(value) else copy.deepcopy(value)
        if set(moments) != {"exp_avg", "exp_avg_sq"} or scalar["step"].item() != step:
            raise ValueError("Expected complete Adam first/second moments at the checkpoint step")
        moment_parts.append(moments)
        scalars.append(scalar)
    export = source / "pretrained_model"
    header = weight_header(export)
    data_end = max(value["data_offsets"][1] for value in header.values())
    with (export / "model.safetensors").open("rb") as stream:
        import struct
        header_bytes, = struct.unpack("<Q", stream.read(8))
    if (export / "model.safetensors").stat().st_size != 8 + header_bytes + data_end:
        raise ValueError("Source model export is incomplete")
    temp = destination.with_name(destination.name + f".incomplete.{os.getpid()}")
    temp.mkdir(parents=True, exist_ok=False)
    target = temp / "pytorch_model"
    target.mkdir()
    ds_config = copy.deepcopy(states[0]["ds_config"])
    batch_size = ds_config["train_batch_size"]
    if batch_size % world_size:
        raise ValueError("Effective batch size must be divisible by the target GPU count")
    micro_batch = batch_size // world_size
    ds_config.update(train_micro_batch_size_per_gpu=micro_batch, gradient_accumulation_steps=1)
    fragment_type = type(next(iter(opts[0]["param_slice_mappings"][0].values())))
    records = []
    for rank in range(world_size):
        new = dict(states[0])
        new["ds_config"] = ds_config
        opt = dict(opts[0])
        new["optimizer_state_dict"] = opt
        opt.update(base_optimizer_state={"param_groups": copy.deepcopy(groups), "state": {}},
                   single_partition_of_fp32_groups=[], group_paddings=[],
                   partition_count=[world_size] * len(groups), param_slice_mappings=[])
        checks = []
        for group_id, (group, count) in enumerate(zip(groups, group_sizes, strict=True)):
            partition_size = math.ceil(count / (2 * world_size)) * 2
            start = rank * partition_size
            length = max(0, min(partition_size, count - start))
            opt["group_paddings"].append(partition_size - length)
            master = partition_vector(fp32_parts[group_id], start, length)
            opt["single_partition_of_fp32_groups"].append(master)
            state = {name: value.clone() if torch.is_tensor(value) else copy.deepcopy(value)
                     for name, value in scalars[group_id].items()}
            for name, parts in moment_parts[group_id].items():
                state[name] = partition_vector(parts, start, length, partition_size)
            opt["base_optimizer_state"]["state"][group["params"][0]] = state
            mapping, offset = OrderedDict(), 0
            for name, shape in shapes[group_id].items():
                lo, hi = max(start, offset), min(start + length, offset + shape.numel())
                if hi > lo:
                    mapping[name] = fragment_type(numel=hi - lo, start=lo - start)
                offset += shape.numel()
            opt["param_slice_mappings"].append(mapping)
            checks.append((start, length))
        path = target / f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt"
        torch.save(new, path)
        restored = load(path)["optimizer_state_dict"]
        for group_id, (start, length) in enumerate(checks):
            assert_partition_equal(restored["single_partition_of_fp32_groups"][group_id], fp32_parts[group_id], start, length)
            key = groups[group_id]["params"][0]
            restored_state = restored["base_optimizer_state"]["state"][key]
            for name, parts in moment_parts[group_id].items():
                assert_partition_equal(restored_state[name], parts, start, length)
            if restored_state["step"].item() != step:
                raise ValueError("Adam step was not preserved")
        records.append({"rank": rank, "bytes": path.stat().st_size, "optimizer_step": step,
                        "all_master_parameters_and_moments_equal_source": True})
        print(json.dumps({"event": "optimizer_partition_converted", **records[-1], "time": event_time()}), flush=True)
        del restored, new, opt, state, master
    model = dict(model)
    model.update(dp_world_size=world_size, ds_config=ds_config)
    torch.save(model, target / "mp_rank_00_model_states.pt")
    model_check = load(target / "mp_rank_00_model_states.pt")
    for name, value in model["module"].items():
        if not torch.equal(model_check["module"][name], value):
            raise ValueError(f"Converted model tensor {name} differs from source")
    for name in ("data_features.json", "progress.json", "custom_checkpoint_0.pkl", "latest"):
        shutil.copy2(source / name, temp / name)
    plan = json.loads((source / "launch_plan.json").read_text())
    plan.update(gpus=list(range(world_size)), world_size=world_size, per_gpu_batch_size=micro_batch,
                gradient_accumulation_steps=1, source_world_size=old_world)
    write_json(temp / "launch_plan.json", plan)
    new_rank_seeds = {}
    for rank in range(old_world, world_size):
        digest = hashlib.sha256(f"XR-1:{source}:{step}:added-rank:{rank}".encode()).digest()
        seed = int.from_bytes(digest[:8], "little") % (2**32 - 1)
        while seed in new_rank_seeds.values():
            seed = (seed + 1) % (2**32 - 1)
        new_rank_seeds[str(rank)] = seed
    for rank in range(world_size):
        source_rank = rank % old_world
        rng = torch.load(source / f"random_states_{source_rank}.pkl", map_location="cpu", weights_only=False)
        if "torch_cuda_manual_seed" in rng:
            cuda_states = rng["torch_cuda_manual_seed"]
            if not cuda_states:
                raise ValueError("Source checkpoint has no CUDA RNG states")
            rng["torch_cuda_manual_seed"] = [cuda_states[index % len(cuda_states)].clone()
                                             for index in range(world_size)]
        torch.save(rng, temp / f"random_states_{rank}.pkl")
    (temp / "pretrained_model").symlink_to(export, target_is_directory=True)
    report = {"status": "passed", "source_checkpoint": str(source), "checkpoint_step": step,
              "source_world_size": old_world, "target_world_size": world_size,
              "trainable_parameters": sum(group_sizes),
              "rng_source_rank_mapping": [rank % old_world for rank in range(world_size)],
              "new_rank_seeds": new_rank_seeds,
              "added_ranks_seeded_on_resume": bool(new_rank_seeds),
              "dataloader_cursor_restored": False, "model_parameters_equal_source": True,
              "optimizer_partitions": records, "time": event_time()}
    write_json(temp / "resharding.json", report)
    temp.replace(destination)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--world-size", type=int, choices=(4, 8), default=4)
    args = parser.parse_args()
    print(json.dumps(reshard(args.source, args.destination, args.world_size)), flush=True)


if __name__ == "__main__":
    main()
