# Unified Evaluation Validation — December 10, 2026

These checks validate the published launch workflow, adapter contracts, and worker lifecycle. They do not certify benchmark-wide task success or a fresh installation of every host dependency.

## Portable and runtime checks

- **46 portable CPU contracts passed**, including custom adapter routing, checkpoint-format separation, generated configurations, random-episode accounting, action ordering, interpolation, socket communication, and invalid-output handling. The tests use temporary fixtures rather than a private `local.json`.
- **Five FastWAM native runtime checks passed** in the newly built image, with CUDA available. These use a tiny synthetic model to test strict loading, native processing, cached text input, and output decoding; they are separate from the trained-weight checks below.
- Built the simulator and all six preset policy images using `portable/evaluation/runtime/build.py` and repository Dockerfiles. Native Psi0, GR00T, and XiaomiXR1 module imports passed. Dependency checks passed for the shared/native, pi05, GR00T, and FastWAM environments. The three import-only models have not completed real-weight closed-loop acceptance here.
- Installed a **fresh shared scene/controller runtime** from the locally cached pinned XR1 asset archive with the current Git code and verified controller hashes. Verified the existing full40 delivery (6,461 files plus eight external dependencies), then freshly prepared H01 and R01 assets. This did not repeat the multi-gigabyte network downloads or reinstall the existing Isaac Sim host environment.
- Passed the existing dataset downloader, methods CLI, conversion-boundary, resource-manifest, scene-split, and phase-scoring checks. Installed the CLI wheel offline and passed `doctor`. Scene code inventories required no changes.
- Parsed README Bash blocks and checked Python/JSON syntax and local documentation links. The release inventory is regenerated for this change.

## Real-weight closed-loop execution

Hardware: Linux, one RTX 4090. Renderer: Isaac Sim 5.1.0 in an existing Python 3.11 environment. Physics: MuJoCo 3.3.1. Each invocation generated a fresh validated random start. No fixed-bank start was selected.

| Adapter | Public task | Scored seconds | Policy calls | Task verdict | Execution error | Workers stopped |
|---|---|---:|---:|---|---|---|
| XR1 (`MyTrainedPolicy` custom configuration) | H01 | 180 | 900 | FAILURE | None | Yes |
| FastWAM | R01 | 1 | 5 | FAILURE | None | Yes |
| pi05 | R01 | 1 | 5 | FAILURE | None | Yes |

The XR1 run followed `configure`, `init-adapter --from-model XR1 --name MyTrainedPolicy`, `prepare`, and `run --model-config ...` from the README, without registering the display name. It reached the full 180-second scoring deadline, saved 9,101 trajectory states including standing stabilization, and failed the `location` and `control` conditions. This confirms a complete functioning evaluation path, not successful box manipulation for that random start.

FastWAM and pi05 used the new locally built `eval-v1` images and real trained checkpoints. Their one-second R01 diagnostics each completed five policy calls and saved physical outcomes and trajectories. This shortened horizon is not a task-success evaluation. Public R01 maps to internal R08 through the shipped task-numbering manifest.

## FastWAM correction and remaining limits

Measured state fingers are index-first; native teleoperation action fingers are already thumb-first. The adapter and preset explicitly separate these contracts. Reapplying the observation permutation to predicted fingers was a wiring error. Regression tests retain asymmetric hand targets in the correct physical order.

In the earlier full R01 same-start diagnostic, the corrected adapter still failed the barcode-scanning condition. The correction removes a demonstrated inference error; it does not establish a successful R01 policy. Model quality and other unverified platform differences remain separate from this confirmed fix.

Custom architectures require an implemented loader, preprocessing, and conversion to the documented SONIC64 plus 14 hand-target action contract. Compatible trained weights and auxiliary model resources remain external prerequisites. Host/driver compatibility, fresh-machine installation, and full-rollout behavior of the three import-only presets require further validation on their target systems. Local runs are marked `formal_baseline=false` and do not constitute the paper's aggregate benchmark results.
