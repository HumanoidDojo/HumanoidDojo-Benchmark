# Local Closed-Loop Pipeline Diagnostic Note

Before releasing the full 40,000-step XR-1 H01/01 reproduction pipeline ([`portable/xr1_h01/README.md`](../portable/xr1_h01/README.md)), the closed-loop simulation, rendering, trajectory recording, and offline stage-score reconciliation harness was validated end-to-end on a single NVIDIA RTX 4090 using a 50-step diagnostic checkpoint on `H01`:

- **Policy & Render Frames**: `900 / 900` synchronized calls
- **Physics Steps / Scored Steps**: `91,000 / 90,000` (`500 Hz` MuJoCo + `2.0 s` standing settle)
- **Online vs. Offline Score Agreement**: `True` (identical phase and terminal verdicts, verified embedded checkpoint and initial-state bindings)
- **Container Isolation**: Network disabled (`--network=none`) with read-only mounts for code, scene assets, and checkpoints

See [`portable/xr1_h01/README.md`](../portable/xr1_h01/README.md) for full closed-loop reproduction with 40,000-step fine-tuned policies, and [`SUPPORT.md`](SUPPORT.md) for module-level verification status.
