# External Resource Delivery Overview

HumanoidDojo separates Git-managed code from externally hosted datasets, scene assets, and upstream weights (see [`resources/catalog.json`](../resources/catalog.json) and [`HF-RESOURCE-BOUNDARY.md`](HF-RESOURCE-BOUNDARY.md)):

| Resource | Hosting & Verification | Policy |
| :--- | :--- | :--- |
| Dataset (v1.0) | [`HumanoidLab/HumanoidDojo`](https://huggingface.co/datasets/HumanoidLab/HumanoidDojo) — 10,618 files (`20,251,307,179` bytes), SHA-256 manifests in `datasets/v1.0/` | All 50 demonstrations per task used for training (multi-rate views are derived from the same 50 episodes) |
| Core 40-Task Physics & Initial States | 40 compiled MuJoCo models and 800 frozen initial-state slots | Checksum-verified via CPU quickstart and scene assembly tools |
| Split Scene Asset Bundles (`v1.0`) | [`HumanoidLab/HumanoidDojo-Scenes`](https://huggingface.co/datasets/HumanoidLab/HumanoidDojo-Scenes) (`scenes/v1.0/`) | Asset-only archives assembled locally with Git-managed runtime code (`runtime/scene-bundles/`) |
| Policy & Controller Checkpoints | Official upstream Hugging Face / ModelScope / GitHub repositories | External dependencies only; never redistributed by HumanoidDojo |
| NVIDIA Isaac Sim 5.1 | Installed separately by users under NVIDIA license terms | Host/container installation recipe only |
