# Xiaomi-Robotics-1 Policy Recipe & Runtime Archive

See [`docs/RUNTIME-ACCEPTANCE.md`](../../docs/RUNTIME-ACCEPTANCE.md) and [`resources/model-status.json`](../../resources/model-status.json) for the verified isolated container training/inference entrypoints (`humanoiddojo train XiaomiXR1` / `humanoiddojo infer XiaomiXR1`). Upstream [`XiaomiRobotics/Xiaomi-Robotics-1-5B`](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-1-5B) and `Qwen3-VL-4B-Instruct` weights are fetched directly from official repositories and not redistributed.

- **Pinned Source Inventory**: [`source-files.json`](source-files.json) (`44` files indexed; fixed snapshot in `portable/native/sources/xiaomi-source/`).
- **Training Recipes**: [`recipe-index.json`](recipe-index.json) (`30 Hz`, `43`-D state / `78`-D action widened to `60/80` via `widen_action_dim.py`, horizon `30`, global batch `64`, `40,000` steps).
- **Observed Dependency Snapshot**: [`environment-record.json`](environment-record.json).
