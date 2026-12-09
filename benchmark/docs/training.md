# Archived Baseline Training Recipes and Hyperparameters

This document summarizes the archived 8-GPU training configurations (`40,000` steps, seed `292285`) across baseline policy families. For active containerized CLI launchers, see [`docs/RUNTIME-ACCEPTANCE.md`](../../docs/RUNTIME-ACCEPTANCE.md).

## Core Apartment / Main Hyperparameter Summary

| Policy | Rate (Hz) | Model State / Action Dim | Horizon | Global Batch | Learning Rate | Scope |
| :--- | ---: | :--- | ---: | ---: | :--- | :--- |
| `Psi0` | 30 | `45 / 80` (from `43 / 78`) | 30 | 128 | `1e-4` | `action_header` |
| `XR1` | 50 | `46 / 78` | 30 / 50 | 128 | `1e-4` | `full_model` (`bf16` ZeRO-2) |
| `FastWAM` | 50 (stride 5 → 10 Hz) | `43 / 78` | 32 | 128 | `1e-4` | `native_video_action_policy` |
| `pi05` | 50 | `80 / 80` (from `43 / 78`) | 16 | 128 | `5e-5` | `full_model` |
| `GR00T` | 50 | `132 / 132` (from `46 / 78`) | 40 | 128 | `1e-4` | `full_model` |
| `StarVLA` | 50 | `43 / 78` | 16 | 128 | `1e-5` | `full_model` |
| `XiaomiXR1` | 30 | `60 / 80` (from `43 / 78`) | 30 | 64 | Per-suite config | `full_model` |

Per-file component hashes are indexed in `manifests/training-components.json`, and canonical public task-group mappings are stored in `public/recipes/`.
