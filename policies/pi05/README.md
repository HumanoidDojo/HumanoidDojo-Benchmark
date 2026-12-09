# π0.5 (OpenPI) Policy Recipe & Runtime Archive

See [`portable/pi05/README.md`](../../portable/pi05/README.md), [`docs/RUNTIME-ACCEPTANCE.md`](../../docs/RUNTIME-ACCEPTANCE.md), and [`resources/model-status.json`](../../resources/model-status.json) for the verified isolated container conversion, training, and reload entrypoints (`humanoiddojo train pi05` / `humanoiddojo infer pi05`). Upstream OpenPI (`gs://openpi-assets/checkpoints/pi05_base/params`) and fine-tuned weights are not redistributed.

- **Pinned Source Inventory**: [`source-files.json`](source-files.json) (`288` files indexed).
- **Training Recipes**: [`recipe-index.json`](recipe-index.json) (`50 Hz`, `43`-D joint state / `78`-D action padded to `80/80`, action horizon `16`, global batch `128`, LR `5e-5`, `40,000` steps).
- **Observed Dependency Snapshot**: [`environment-record.json`](environment-record.json).
