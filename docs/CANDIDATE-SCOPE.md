# Methods and Interfaces Subset Scope

This repository distributes the verified benchmark definitions, CLI tooling, scene runtime code, and isolated policy training/inference adapters:

1. **Zero-Dependency CLI (`humanoiddojo`)**: Offline-installable wheel with explicit input validation for dataset downloads, data conversion, scene assembly, and model dispatch.
2. **Dataset (v1.0) Manifests**: File-level SHA-256 manifests ([`datasets/v1.0/`](../datasets/v1.0/)) covering 50 demonstrations per task.
3. **Tasks, Initial States & Scoring Rules**: 40 `HumanoidDojo-Main` tasks (129 stages, 800 frozen initial states) plus `Dex` (`S01–S04`) and `Tac` scoring specifications.
4. **Baseline Policy Recipes**: Six Conda training adapters plus source snapshots and historical inference recipes for 8 baseline model families (`Psi0`, `XR-1`, `π0.5`, `GR00T`, `FastWAM`, `Xiaomi-Robotics-1`, `StarVLA`, `OpenWAM`).
5. **Integrity Manifests**: Full file inventory in `release/FILES.json` and module status in [`SUPPORT.md`](SUPPORT.md).

Pretrained foundation weights, fine-tuned benchmark checkpoints, and large scene binaries are hosted externally and never bundled in this Git repository.
