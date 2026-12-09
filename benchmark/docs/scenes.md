# Core 40-Task Physics Scenes and Frozen Initial States

Covers `Apartment` (`H01–H10`), `Industry` (`I01–I10`), `Office` (`O01–O10`), and `Retail` (`R01–R10`) — **40 tasks × 20 frozen initial states = 800 evaluation slots** (canonical numbering in `public/tasks.json`; migration protocol in [`numbering.md`](numbering.md)).

- `resources/scenes/full40.tar.zst` (~14.84 GB uncompressed, per-file SHA-256 in `manifests/scene-files.json`) stores each task's compiled MuJoCo 3.3.1 `model.mjb`, `task.json`, and 20 `initial-XX.{npz,json}` slots (metadata JSONs are also unpacked under `resources/scenes/full40/`).
- Each initial-state file records the master seed, episode seed, case ID, sampling bounds, and `model_*` / `data_*` (`qpos`/`qvel`) arrays representing spatially randomized evaluation starts distinct from demonstration frame 0.
- Standard evaluation timing: `500 Hz` physics (`dt = 0.002 s`), `50 Hz` whole-body control, `20` episodes per task, `9,000` maximum scored control steps (`180 s`).
- For full OpenUSD + MuJoCo split scene bundles (`scenes/v1.0/` on Hugging Face `HumanoidLab/HumanoidDojo-Scenes`), see [`docs/SCENE-ASSET-INSTALLATION.md`](../../docs/SCENE-ASSET-INSTALLATION.md).
