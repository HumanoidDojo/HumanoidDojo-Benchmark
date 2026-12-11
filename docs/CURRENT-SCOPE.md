> Current local refactor status: [SIMPLIFICATION.md](SIMPLIFICATION.md). The records below describe the earlier release and do not certify the new Conda evaluation backend.

# Current Repository Scope

## 1. XR-1 H01/01 Closed-Loop Reproduction

[`portable/xr1_h01/README.md`](../portable/xr1_h01/README.md) provides an end-to-end closed-loop reproduction entry for `H01` (slot `01`), covering SHA-256-verified scene assembly, checkpoint verification, containerized runtime setup, initialization preflight, and Isaac Sim 5.1 PathTracing rollout execution (verified on a single NVIDIA RTX 4090).

## 2. Core Benchmark & Policy Scope

- **Tasks & Datasets**: 40 `HumanoidDojo-Main` tasks (129 verifiable stages) with frozen canonical numbering, 4 `HumanoidDojo-Dex` tasks (12 stages), 8 `HumanoidDojo-Tac` configurations (23 stages), and Dataset (v1.0) SHA-256 download manifests ([`datasets/v1.0/`](../datasets/v1.0/)).
- **Baseline Policies**: Method archives and isolated entrypoints for 8 policies (`Psi0`, `XR-1`, `π0.5`, `GR00T`, `FastWAM`, `Xiaomi-Robotics-1`, `StarVLA`, `OpenWAM`). Minimal training/reload/inference acceptance is recorded for 6 policies in [`resources/model-status.json`](../resources/model-status.json); `StarVLA` and `OpenWAM` are retained as method archives.
- **Scene Split Architecture**: Large scene assets live on Hugging Face (`HumanoidLab/HumanoidDojo-Scenes` under `scenes/v1.0/`), while scene runtime Python/config files are versioned in Git under [`runtime/scene-bundles/`](../runtime/scene-bundles/) and assembled via [`SCENE-ASSET-INSTALLATION.md`](SCENE-ASSET-INSTALLATION.md).
- **Zero Embedded Weights or Credentials**: This repository excludes dataset payloads, model/controller checkpoints, virtual environments, Docker images, and credentials.
