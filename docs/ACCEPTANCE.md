# Refactoring acceptance record

The reference version is `bbe7659c36217ceb8dddc7bd1b8e72df3f73090c`. The reorganization preserves the original models, losses, optimizers, numeric data processing, controllers, and scoring rules. Added adapters and execution modes are recorded separately. **Equivalence across all methods, tasks, and complete closed loops has not been established.**

## Acceptance scope

- Main/Dex/Tac: training entry points, save/reload, inference, corresponding tasks, and scoring. See the [acceptance matrix](../resources/acceptance-matrix.json) for full task coverage and closed-loop status.
- Real: deployment/collection software startup, offline data, and training integration; task scoring and connected hardware are outside the required scope.
- Latest quick checks: ten complete demonstrations, three optimizer updates, full save/reload, then three inference calls per case. Original 30/50 Hz clocks, batch sizes, models, and 40,000-step scheduler targets are retained. Episodes are not sliced and original assertions are not removed.
- Existing Main/H10 two-update before/after comparisons remain. User acceptance of three methods' native numerical variation applies only to those measured cases.

## Completed source, CPU, and existing comparisons

The 4,280 frozen grouped files cover models, training workers, scene controllers, data contracts, and task recipes. Authentication query parameters were removed from one non-executable LeRobot README only. Original hashes remain unchanged; the fixed document path and before/after SHA values are checked separately, and algorithm source identities match.

CPU regressions passed without skips: 62 original-repository tests versus 213 reorganized-repository tests, and 46 original-evaluation tests versus 88 reorganized-evaluation tests. See the [CPU report](../validation/simplification/cpu-verification.json) for frozen task, data, control, and scoring regressions. These checks do not replace GPU closed-loop validation.

All six Main/H10 methods completed original/current two-update training comparisons with the same data, configuration, and seed. XR1, Psi0, and π0.5 parameters are bitwise identical. GR00T, FastWAM, and XiaomiXR1 are accepted within the user-approved original-repeat variation; strict-equality fields are still retained. Independently rendered closed loops are not bitwise identical. Independent original-stride5 FastWAM episodes also differ in phase scores, so no all-task equivalence is claimed. See the [comparison details](SIMPLIFICATION.md) for measured values and scope.

## Ten episodes, three updates, three inference calls

All 18 checks ended: ten completed training, full reload, and three inference calls; eight triggered original tactile assertions after three updates. None remain pending, and failed cases were not relabeled as passes.

| Method | Dex five-finger, no touch | Tac five-finger | Tac gripper |
|---|---|---|---|
| XR1 | Full short check passed | Full short check passed | Full short check passed; added point66 support |
| Psi0 | Full short check passed | Full short check passed | Full short check passed; added point66 support |
| π0.5 | Full short check passed | Original tactile assertion failed | Original tactile assertion failed |
| GR00T | Full short check passed | Original tactile assertion failed | Original tactile assertion failed |
| FastWAM | Full short check passed | Original tactile assertion failed | Original tactile assertion failed |
| XiaomiXR1 | Full short check passed | Original tactile assertion failed | Original tactile assertion failed |

A "full short check passed" establishes native training, full checkpoint reload, and three finite action outputs on that data scope only. It does not establish convergence, tactile effectiveness, task success rate, or full original/current equivalence.

GR00T gradient tracing showed that the original `get_train_dataloader` returns a sequential DataLoader and does not use the defined balanced sampler. Actual tactile inputs were all zero in the first three updates, giving zero first-layer CNN gradients and no encoder parameter changes, so the original checks failed. Contact first appears at frame 306/761 of the first five-finger/gripper episode respectively. The fusion output layer itself has gradients and updates. Original sampling, precision, learning rate, and assertions remain unchanged. See the [gradient evidence](../validation/simplification/GR00T-quick10-native3-gradient-trace-summary.json).

The original FastWAM five-finger assertions recorded zero difference for identical inputs, masking, and real versus zeroed touch. The combined Xiaomi and π0.5 assertions did not save every component value, so unmeasured values are not inferred to be zero. All failed exit codes remain; no modified success marker is substituted.

Startup-configuration issues found in the first checks were handled separately: π0.5 reconstructs its LeRobot dependency from the frozen source and supplement inventory; XR1/Psi0 explicitly select an existing CUDA toolkit. Original failure logs and corrected results are retained separately. Published code does not include training data or model weights.

See the [quick-check status](../validation/simplification/quick10-acceptance-status.json) for machine-readable results and the [self-trained model guide](SELFTRAINED-SUITES.md) for execution. Real software and offline checks are documented in the [Real guide](REAL.md).

## Tactile data path audit

The user-confirmed tactile data root is `/gaozt-test1/guoerxin/guobench/Dataset.v4/Humanoid-Tac` on the server, containing `five-finger` and `gripper`. Subsequent tactile tasks bind this path explicitly.

Historical short checks used prepared views under `dataset_v4_clear/dex/{five-finger,gripper}`. That directory on the machine contains actual nonzero `observation.tactile.tacmap` columns. The non-tactile version is stored separately as `five-finger-notac`. These are independent file copies; names alone do not establish their content.

The selected ten episodes across two hand types and 30/50 Hz views, totaling 40 complete episodes, were compared with the user-confirmed root. All 240 SHA256 comparisons of parquet, videos, and related metadata matched. Training state/action/tactile arrays also matched the raw files exactly. Original run paths and failed exit codes are therefore retained, and existing checks using the same data are reused. Correcting a path description is not recorded as a new training run, and the eight failures remain failures.

See the [tactile data provenance audit](../validation/simplification/tactile-source-provenance-audit.json) for paths, hashes, and array comparisons. S01 episode 0 contains 555 nonzero-contact frames, starting at frame 306. GR00T reading zero-touch opening frames in its first three updates is consistent with tactile evidence later in the complete dataset.
