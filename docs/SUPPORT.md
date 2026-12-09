# Module Capabilities and Verification Matrix

This repository distributes benchmark specifications, scene runtime code, and policy training/evaluation adapters (no pretrained or fine-tuned model weights are redistributed).

| Module | Verified Scope | Boundaries |
| :--- | :--- | :--- |
| CLI & CPU Contracts | Zero-dependency wheel builds/installs offline; CLI command routing and 7-stage CPU contract suite pass | Does not install CUDA, MuJoCo/Isaac runtimes, or ML frameworks on the host |
| Dataset (v1.0) Manifests | Full 10,618-file (`20.25 GB`) SHA-256 inventory sealed across 50 episodes/task | Multi-rate exports (`30 Hz` / `50 Hz`) are derived views of the same 50 demonstrations |
| `Psi0` Conversion & Runtime | `H01` sample download + offline CPU conversion (`43`-D state / `78`-D action), 8-GPU diagnostic step, strict 962-tensor reload, and inference check | Full 40,000-step multi-task training requires external cluster execution |
| `XR-1` Runtime & `H01/01` Closed-Loop | 8-GPU diagnostic training/reload plus end-to-end `H01/01` Isaac Sim 5.1 PathTracing closed-loop reproduction ([`portable/xr1_h01/README.md`](../portable/xr1_h01/README.md)) | Base and fine-tuned weights are user-supplied or verified externally |
| `π0.5`, `GR00T`, `FastWAM`, `Xiaomi-Robotics-1` | Isolated 1-step parameter update, independent process reload, and 2-call inference contract check | Full 40,000-step recipes provided in [`policies/`](../policies/) |
| `StarVLA`, `OpenWAM` | Pinned source archives, configuration recipes, and environment manifests | Archived as method references (`skipped_by_owner` in `resources/model-status.json`) |
| 44-Task Stage Scoring | Unified rubric and synthetic/offline contract checks across 40 `Main` tasks (129 stages) and 4 `Dex` tasks (12 stages) | Live physical scoring requires full MuJoCo + Isaac Sim closed-loop rollout execution |
| Split Scene Bundles (`v1.0`) | SHA-256-verified HF asset archives + Git-managed runtime code reassembly ([`SCENE-ASSET-INSTALLATION.md`](SCENE-ASSET-INSTALLATION.md)) | External controller weights and Isaac Sim 5.1 are installed separately |
