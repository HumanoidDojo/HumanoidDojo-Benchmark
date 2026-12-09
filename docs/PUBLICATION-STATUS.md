# Release Scope and Verification Boundaries

See [`CURRENT-SCOPE.md`](CURRENT-SCOPE.md) and the root [`README.md`](../README.md) for current entrypoints.

| Component | Verification Status |
| :--- | :--- |
| Zero-Dependency CLI & CPU Contracts | Offline wheel installation, manifest checks, and 40-task / 129-stage contract tests passing |
| Dataset (v1.0) Manifests & Sample Conversion | Full 10,618-file SHA-256 inventory sealed; `H01` sample download and offline conversion verified |
| Baseline Policy Runtime Entries | Minimal update, reload, and inference verified across 6 policies (`Psi0`, `XR-1`, `π0.5`, `GR00T`, `FastWAM`, `Xiaomi-Robotics-1`); method archives retained for `StarVLA` and `OpenWAM` |
| Closed-Loop Isaac Sim Reproduction | Verified on `XR-1` `H01/01` with Isaac Sim 5.1 PathTracing ([`portable/xr1_h01/README.md`](../portable/xr1_h01/README.md)) |
| Asset & License Documentation | Component-level notices and provenance records indexed in [`ASSET-REVIEW-STATUS.md`](ASSET-REVIEW-STATUS.md) and [`THIRD_PARTY.md`](../THIRD_PARTY.md) |

This repository distributes benchmark code, task specifications, and training/evaluation adapters only; model checkpoints are not redistributed.
