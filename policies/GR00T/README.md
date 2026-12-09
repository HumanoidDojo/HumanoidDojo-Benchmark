# NVIDIA Isaac-GR00T N1.7 Policy Recipe & Runtime Archive

See [`docs/RUNTIME-ACCEPTANCE.md`](../../docs/RUNTIME-ACCEPTANCE.md) and [`resources/model-status.json`](../../resources/model-status.json) for the verified isolated container training/inference entrypoints (`humanoiddojo train GR00T` / `humanoiddojo infer GR00T`). Upstream `nvidia/GR00T-N1.7-3B` and Cosmos checkpoints are fetched directly from official repositories and never redistributed here.

- **Pinned Source Inventory**: [`source-files.json`](source-files.json) (`315` source files audited; fixed snapshot in `portable/native/sources/groot-source/`).
- **Training Recipes**: [`recipe-index.json`](recipe-index.json) (`50 Hz`, `46`-D state / `78`-D action padded to `132/132`, horizon `40`, global batch `128`, `40,000` steps).
- **Observed Dependency Snapshot**: [`environment-record.json`](environment-record.json).

Run training and inference inside isolated containers with explicit `--bindings` via `portable/native/run.py`.
