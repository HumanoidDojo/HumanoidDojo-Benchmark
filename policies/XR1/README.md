# XR-1 Policy Recipe & Runtime Archive

See [`portable/xr1/README.md`](../../portable/xr1/README.md) for isolated container data-view validation, training, and checkpoint reload, and [`portable/xr1_h01/README.md`](../../portable/xr1_h01/README.md) for turnkey `H01/01` closed-loop Isaac Sim 5.1 PathTracing reproduction. Upstream [`X-Humanoid/XR-1-Stage2`](https://modelscope.cn/models/X-Humanoid/XR-1-Stage2) and fine-tuned weights are not redistributed.

- **Pinned Source Inventory**: [`source-files.json`](source-files.json) + 20 upstream dataset helper modules in `portable/xr1/source-supplement/`.
- **Training Recipes**: [`recipe-index.json`](recipe-index.json) (`50 Hz`, `46`-D state / `78`-D action, horizon `30` / `50`, `bf16` AdamW + DeepSpeed ZeRO-2, `40,000` steps).
- **Observed Dependency Snapshot**: [`environment-record.json`](environment-record.json).
