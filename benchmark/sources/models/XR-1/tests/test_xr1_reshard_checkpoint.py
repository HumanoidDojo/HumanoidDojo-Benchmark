"""CPU checks for exact optimizer repartitioning and newly added rank RNGs."""

from collections import OrderedDict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from h01_training import seed_added_rank
from xr1_reshard_checkpoint import reshard


@dataclass
class Fragment:
    numel: int
    start: int


class CheckpointRepartitionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="xr1-reshard-test-")
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.step = 70000
        self.shapes = [OrderedDict(a=torch.Size([13]), b=torch.Size([34])),
                       OrderedDict(c=torch.Size([17]), d=torch.Size([16]))]
        self.values = [torch.arange(47, dtype=torch.float32), torch.arange(33, dtype=torch.float32) + 1000]
        self.make_source()

    def tearDown(self):
        self.temp.cleanup()

    def make_source(self):
        config = {"train_batch_size": 64, "train_micro_batch_size_per_gpu": 16,
                  "gradient_accumulation_steps": 1}
        target = self.source / "pytorch_model"
        target.mkdir()
        groups = [{"params": [i], "lr": 5e-6, "initial_lr": 1e-4} for i in range(2)]
        for rank in range(4):
            opt = {"zero_stage": 2, "partition_count": [4, 4], "group_paddings": [],
                   "single_partition_of_fp32_groups": [], "param_slice_mappings": [],
                   "base_optimizer_state": {"param_groups": groups, "state": {}}}
            for i, (shapes, vector) in enumerate(zip(self.shapes, self.values, strict=True)):
                size = math.ceil(vector.numel() / 8) * 2
                start = rank * size
                length = max(0, min(size, vector.numel() - start))
                master = vector[start:start + length].clone()
                opt["single_partition_of_fp32_groups"].append(master)
                opt["group_paddings"].append(size - length)
                state = {"step": torch.tensor(float(self.step))}
                for name, values in (("exp_avg", vector / 100), ("exp_avg_sq", vector.square() / 10000)):
                    padded = torch.zeros(size)
                    padded[:length] = values[start:start + length]
                    state[name] = padded
                opt["base_optimizer_state"]["state"][i] = state
                mapping, offset = OrderedDict(), 0
                for name, shape in shapes.items():
                    lo, hi = max(start, offset), min(start + length, offset + shape.numel())
                    if hi > lo:
                        mapping[name] = Fragment(numel=hi - lo, start=lo - start)
                    offset += shape.numel()
                opt["param_slice_mappings"].append(mapping)
            torch.save({"optimizer_state_dict": opt, "ds_config": config, "ds_version": "fixture"},
                       target / f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt")
            generator = torch.Generator().manual_seed(42 + rank)
            torch.save({"torch_manual_seed": generator.get_state(),
                        "torch_cuda_manual_seed": [torch.tensor(list(struct.pack("<QQ", 42 + i, 80)), dtype=torch.uint8) for i in range(4)]},
                       self.source / f"random_states_{rank}.pkl")
        module = {}
        for shapes, vector in zip(self.shapes, self.values, strict=True):
            offset = 0
            for name, shape in shapes.items():
                module[name] = vector[offset:offset + shape.numel()]
                offset += shape.numel()
        torch.save({"module": module, "param_shapes": self.shapes, "dp_world_size": 4,
                    "mp_world_size": 1, "global_steps": self.step, "ds_config": config},
                   target / "mp_rank_00_model_states.pt")
        export = self.source / "pretrained_model"
        export.mkdir()
        raw = torch.cat(self.values).numpy().tobytes()
        header = json.dumps({"tensor": {"dtype": "F32", "shape": [80], "data_offsets": [0, len(raw)]}}).encode()
        (export / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + raw)
        (self.source / "progress.json").write_text(json.dumps({"global_step": self.step}))
        (self.source / "launch_plan.json").write_text(json.dumps({"steps": 80000, "effective_batch_size": 64}))
        (self.source / "data_features.json").write_text("{}")
        (self.source / "latest").write_text("pytorch_model")
        torch.save({"last_epoch": self.step}, self.source / "custom_checkpoint_0.pkl")

    def check_tensors(self, checkpoint, world):
        states = [torch.load(checkpoint / "pytorch_model" / f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt",
                             map_location="cpu", weights_only=False)["optimizer_state_dict"] for rank in range(world)]
        for group_id, vector in enumerate(self.values):
            masters = [state["single_partition_of_fp32_groups"][group_id] for state in states]
            self.assertTrue(torch.equal(torch.cat(masters), vector))
            for name, expected in (("exp_avg", vector / 100), ("exp_avg_sq", vector.square() / 10000)):
                combined = torch.cat([state["base_optimizer_state"]["state"][group_id][name][:master.numel()]
                                      for state, master in zip(states, masters, strict=True)])
                self.assertTrue(torch.equal(combined, expected))
            self.assertTrue(all(state["base_optimizer_state"]["state"][group_id]["step"].item() == self.step for state in states))

    def test_four_eight_four_roundtrip_preserves_all_states_and_padding(self):
        eight = self.root / "eight"
        report = reshard(self.source, eight, 8)
        self.check_tensors(eight, 8)
        self.assertEqual(report["rng_source_rank_mapping"], [0, 1, 2, 3, 0, 1, 2, 3])
        self.assertEqual(set(report["new_rank_seeds"]), {"4", "5", "6", "7"})
        self.assertEqual(len(set(report["new_rank_seeds"].values())), 4)
        plan = json.loads((eight / "launch_plan.json").read_text())
        self.assertEqual(plan["per_gpu_batch_size"], 8)
        for rank in range(8):
            rng = torch.load(eight / f"random_states_{rank}.pkl", map_location="cpu", weights_only=False)
            self.assertEqual(len(rng["torch_cuda_manual_seed"]), 8)
            if rank < 4:
                source = torch.load(self.source / f"random_states_{rank}.pkl", map_location="cpu", weights_only=False)
                self.assertTrue(torch.equal(rng["torch_manual_seed"], source["torch_manual_seed"]))
                self.assertTrue(torch.equal(rng["torch_cuda_manual_seed"][rank], source["torch_cuda_manual_seed"][rank]))
        four = self.root / "four"
        back = reshard(eight, four, 4)
        self.check_tensors(four, 4)
        self.assertFalse(back["new_rank_seeds"])
        self.assertEqual(json.loads((four / "launch_plan.json").read_text())["per_gpu_batch_size"], 16)
        self.assertFalse(torch.cuda.is_initialized())

    def test_only_added_ranks_receive_new_reproducible_seeds(self):
        config = {"resume_rank_seeds": {"4": 1234567}}
        before = torch.get_rng_state().clone()
        self.assertIsNone(seed_added_rank(config, 0))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(seed_added_rank(config, 4), 1234567)
        first = torch.rand(8)
        seed_added_rank(config, 4)
        self.assertTrue(torch.equal(first, torch.rand(8)))
        native = torch.get_rng_state().clone()
        self.assertIsNone(seed_added_rank({}, 4))
        self.assertTrue(torch.equal(native, torch.get_rng_state()))
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main()
