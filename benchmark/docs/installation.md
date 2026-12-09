# Model Environment Observations and Container Build Notes

Canonical public task IDs follow `user-reordered-20261128-v2` ([`numbering.md`](numbering.md)), while archived model sources under `sources/models/` retain their original snapshot structure. For active CLI and container launchers, see the root [`README.md`](../../README.md) and [`docs/RUNTIME-ACCEPTANCE.md`](../../docs/RUNTIME-ACCEPTANCE.md).

## 1. CPU Scoring & Scene Verification Runtime

Run `./isolated.sh verify` from `benchmark/`. The base container digest is pinned in `runtime/image.txt`, and all 16 wheels in `runtime/wheels/` are verified against `runtime/requirements.lock` and installed offline (`pip --no-index --require-hashes`).

## 2. Observed Baseline Policy Python Stacks

Recorded from each baseline policy's isolated training interpreter (`manifests/model-environments.json` and `manifests/source-versions.json`):

| Policy | Python | PyTorch | Transformers | DeepSpeed | Archived Source Path |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `Psi0` | 3.11.15 | 2.7.0 | 4.57.1 | 0.17.1 | `sources/models/Psi0` |
| `XR1` | 3.12.1 | 2.9.0+cu128 | 4.49.0 | 0.17.6 | `sources/models/XR-1/source` |
| `pi05` | 3.11.18 | 2.7.1 | 4.53.2 | — | `sources/models/pi05/external/openpi` |
| `GR00T` | 3.12.1 | 2.9.0+cu128 | 4.49.0 | 0.17.6 | `sources/models/Isaac-GR00T` |
| `FastWAM` | 3.11.18 | 2.7.1+cu128 | 4.49.0 | 0.18.5 | `sources/models/FastWAM` |
| `StarVLA` | 3.11.18 | 2.6.0 | 4.57.0 | 0.16.9 | `sources/models/starvla/source` |
| `OpenWAM` | 3.10.12 | 2.8.0 | 5.20.2 | — | `sources/models/OpenWAM` |
| `XiaomiXR1` | 3.11.18 | 2.8.0+cu128 | 4.57.1 | 0.18.9 | `sources/models/Xiaomi-Robotics-1/sonic` |

Always provision a separate GPU container per policy family—never install multiple VLA/WAM stacks into a single shared virtual environment.
