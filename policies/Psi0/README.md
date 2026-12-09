# Ψ0 (Psi0) Policy Recipe & Runtime Archive

See [`portable/psi0/README.md`](../../portable/psi0/README.md), [`docs/PSI0-QUICKSTART.md`](../../docs/PSI0-QUICKSTART.md), and [`docs/TRAINING-PREPARATION.md`](../../docs/TRAINING-PREPARATION.md) for verified isolated CPU conversion, source reconstruction, GPU wheelhouse preparation, training, and reload entrypoints. Upstream [`USC-PSI-Lab/psi-model`](https://huggingface.co/USC-PSI-Lab/psi-model) and CLIP weights are fetched externally (`portable/psi0/weights/README.md`).

- **Pinned Source Inventory**: [`source-files.json`](source-files.json) (`1,060` files indexed).
- **Training Recipes**: [`recipe-index.json`](recipe-index.json) (`30 Hz`, `43`-D joint state / `78`-D action padded to `45/80`, horizon `30`, global batch `128`, LR `1e-4`, `40,000` steps).
- **Observed Dependency Snapshot**: [`environment-record.json`](environment-record.json).
