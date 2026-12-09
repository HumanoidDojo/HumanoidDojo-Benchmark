# Runtime Acceptance Summary Across Baseline Policies

Summary of minimal container training-step and checkpoint-reload verification recorded in `validation/runtime/` and [`resources/model-status.json`](../resources/model-status.json):

| Policy | Diagnostic Training Step | Independent Reload & Inference | Validation Record |
| :--- | :--- | :--- | :--- |
| `Psi0` | 50-step diagnostic | 3 verified inference calls | `validation/runtime/psi0-prior-training.json`, `psi0-xr1-summary.json` |
| `XR-1` | 50-step diagnostic (plus 40k `H01/01` entry) | 3 verified inference calls | `validation/runtime/xr1-prior-training.json`, `psi0-xr1-summary.json` |
| `π0.5` | 1-step isolated update | Independent reload + 2 inference calls | `validation/runtime/pi05-train`, `pi05-reload` |
| `GR00T` | 1-step isolated update | Independent reload + 2 inference calls | `validation/runtime/groot-train-v4`, `groot-reload-v2` |
| `FastWAM` | 1-step isolated update | Independent reload + 2 inference calls | `validation/runtime/fastwam-train-v3`, `fastwam-reload` |
| `Xiaomi-Robotics-1` | 1-step isolated update | Independent reload + 2 inference calls | `validation/runtime/xiaomi-train-v4`, `xiaomi-reload` |

`StarVLA` and `OpenWAM` are archived as method references (`skipped_by_owner`). All diagnostic checks validate entrypoint execution and tensor contracts under offline, read-only container isolation rather than full-budget benchmark scores.
