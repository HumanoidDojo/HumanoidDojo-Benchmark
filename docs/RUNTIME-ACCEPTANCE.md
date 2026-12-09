# Minimal Training and Inference Acceptance

This document summarizes the containerized training-step, checkpoint-reload, and action-shape verification entries across supported baseline policies. Diagnostic acceptance verifies real data loading, parameter updates, independent process reload, and valid output tensor contracts; it does not distribute checkpoints or replace full 40,000-step benchmark training.

Per-model verification status is tracked in [`resources/model-status.json`](../resources/model-status.json): `Psi0`, `XR-1`, `π0.5`, `FastWAM`, `Xiaomi-Robotics-1`, and `GR00T` pass isolated update, reload, and inference checks; `StarVLA` and `OpenWAM` are included as reference method archives.

## CLI Entrypoints

After installing the lightweight `humanoiddojo` CLI, model commands forward directly to isolated adapters without importing ML frameworks in the host CLI environment:

```bash
humanoiddojo --repo /absolute/HumanoidDojo-Benchmark train pi05 -- --help
humanoiddojo --repo /absolute/HumanoidDojo-Benchmark infer pi05 -- --help
humanoiddojo --repo /absolute/HumanoidDojo-Benchmark train FastWAM -- --help
humanoiddojo --repo /absolute/HumanoidDojo-Benchmark infer GR00T -- --help
humanoiddojo --repo /absolute/HumanoidDojo-Benchmark infer Psi0 -- --help
```

- **`Psi0`, `XR-1`, `π0.5`**: Use their respective `portable/` launchers with explicit container image digests, dataset directories, base weights, and tokenizers.
- **`FastWAM`, `Xiaomi-Robotics-1`, `GR00T`**: Use `portable/native/run.py` for single-step container diagnostics, while full multi-GPU training recipes reside under [`policies/`](../policies/):

```bash
humanoiddojo --repo /absolute/HumanoidDojo-Benchmark train GR00T --   --bindings /absolute/workspace/groot-bindings.json   --image sha256:REPLACE_WITH_VERIFIED_IMAGE_ID   --gpus 0 --output /absolute/workspace/groot-train
```

## Required Local Binding Keys (`--bindings`)

All paths in `--bindings` must be explicit absolute host directories (never store credentials in binding files):

| Policy | Required Keys |
| :--- | :--- |
| All native policies | `python` (CPython root), `cuda`, `ffmpeg`, `data` |
| `GR00T` | `packages` (Python 3.12 `site-packages`), `weights` (GR00T base weights), `cosmos` (pinned Cosmos snapshot) |
| `FastWAM` | `foundation` (`Wan2.2-TI2V-5B`), `action_weights` (ActionDiT directory), `text_cache` (task prompt T5 embeddings) |
| `Xiaomi-Robotics-1` | `packages`, `packages_base` (Python 3.11 deps), `weights` (adapted 80-dim state weights), `adam` (FusedAdam binary), `qwen` (`Qwen3-VL-4B-Instruct` config & tokenizer) |
| `infer` mode (additional) | `checkpoint` (directory produced by training) |

Source snapshots are SHA-256-verified before launch. Inputs are mounted read-only inside network-disabled (`--network=none`) containers, and outputs must target a fresh workspace directory outside the repository. `GR00T` and `FastWAM` consume 50 Hz Dataset (v1.0) trajectories, while `Xiaomi-Robotics-1` consumes 30 Hz trajectories (all 50 episodes per task). The 43-DoF joint vector is selected and ordered semantically from the 46-D proprioceptive state according to each model's modality config rather than slicing the first 43 indices.
