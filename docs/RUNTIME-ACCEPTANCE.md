# Runtime acceptance

## Current Conda training

All six models completed two optimizer updates, saved checkpoints and exited normally on A800 GPUs on December 10, 2026. GR00T used one GPU; XR1, Psi0, pi05, FastWAM and XiaomiXR1 used eight. Training used H10 with all 50 demonstrations available to the loader.

See [installation and training commands](CONDA-TRAINING.md) and the [machine-readable acceptance record](../validation/conda-training/smoke-20261210.json). Fresh-machine installation, resume, checkpoint reload and convergence were not validated by those runs.

## Historical inference and simulation

The records under `validation/runtime/` retain the earlier train/save/reload and inference diagnostics. They describe their original environment and revision, not the newly published Conda checkpoints. Docker training entrypoints have been removed; separate legacy inference/probe and simulation code remains.

[XR1 H01 reproduction](../portable/xr1_h01/README.md) describes the closed-loop evaluation pipeline. A two-update training smoke is not a simulation success-rate result. StarVLA and OpenWAM remain outside runtime acceptance.
