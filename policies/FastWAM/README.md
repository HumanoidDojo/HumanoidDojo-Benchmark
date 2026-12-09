# Fast-WAM Policy Recipe & Runtime Archive

See [`docs/RUNTIME-ACCEPTANCE.md`](../../docs/RUNTIME-ACCEPTANCE.md) and [`resources/model-status.json`](../../resources/model-status.json) for the verified isolated container training/inference entrypoints (`humanoiddojo train FastWAM` / `humanoiddojo infer FastWAM`). HumanoidDojo distributes training recipes and adapters only; upstream foundation (`Wan2.2-TI2V-5B`, `yuanty/fastwam`) and fine-tuned weights are not bundled.

- **Pinned Source Inventory**: [`source-files.json`](source-files.json) (`82` source files audited; fixed snapshot in `portable/native/sources/fastwam-source/`).
- **Training Recipes**: [`recipe-index.json`](recipe-index.json) (`50 Hz` dataset with `stride=5` effective `10 Hz` action horizon `32`, `43`-D state / `78`-D action, global batch `128`, `40,000` steps).
- **Observed Dependency Snapshot**: [`environment-record.json`](environment-record.json).

Always bind explicit read-only data, foundation weights, T5 prompt cache, and fresh output directories inside an isolated container via `portable/native/run.py` rather than running archived scripts directly on the host.
