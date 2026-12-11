# Simplification and behavior comparisons

Reference version: `bbe7659c36217ceb8dddc7bd1b8e72df3f73090c`. The changes described here were on `codex/simplify-conda`, not automatically committed or uploaded at the time of this record.

## Implemented entry consolidation

- Six methods retain separate original Conda recipes. Training supports selecting one Main task, existing data, and step count; original H10 short-training defaults remain.
- Read existing30 Hz /50 Hz views directly without new splits or resampling; preserve field order, normalization, and training workers.
- Main evaluation adds a default Conda backend with explicit policy, simulation, and Isaac Python. Policy defaults to its training environment. Old configurations without backend retain Docker semantics; reconfigure to migrate.
- Scoring changes from Docker dispatch to explicit Python subprocesses. Current Main stage rules and historical terminal rules retain separate identities.
- Nine original five-finger scorer source/configuration files were restored from the historical workspace, all matching old source-lock SHA256 values. Tac gripper separately restores its historical rules bound to actual original archives.
- `tools/tasks.py` registers all 56 logical tasks and 164 stages, explicitly mapping logical suites to data directories.
- Data-conversion and original-scoring goldens, actual local socket subprocess tests, and before/after comparison tools are provided.
- Original XR1/Psi0 Wuji post-DiT four-task training branches were restored through explicit opt-in entries, retaining original 40k/eight-GPU recipes without marking GPU training accepted.

## Usage

```bash
python tools/setup_training.py XR1
python tools/train.py XR1 --task H01 --data /absolute/path/to/H01/50hz --steps 2
python tools/setup_evaluation.py sim --sim-runtime /absolute/path/to/humanoiddojo-sim-cp311-linux-x86_64-v1.zip
python tools/setup_evaluation.py isaac
```

See [training](../portable/conda_training/README.md), [Conda evaluation](../portable/evaluation/README.md), and [native scoring](../extensions/scoring/README.md) for full arguments. Supply actual paths, weights, and scenes; dry runs do not establish successful loading.

`configs/train/` extends the verified H10 short entry to 40k; it is not the paper's formal multitask recipe. Original [Apartment recipes](../benchmark/recipes/apartment_v3_7models_20261130.json) retain seed 292285, eight GPUs, model-specific batches, and multitask data groups. Other original scene/suite recipes remain in `benchmark/recipes/`. Short comparisons and extended configurations do not establish reproduction of those formal recipes.

```bash
python tools/tasks.py --suite main
python tools/tasks.py --suite dex
python tools/tasks.py --suite tac
python tools/tasks.py --suite real
```

## Limits of behavior evidence

`resources/behavior-reference.json` freezes identities of original model sources, nine training workers, physics/scenes/controllers, data contracts, task numbering, and recipes across4,280 grouped files. Publication cleanup only removed authentication query parameters from a non-executable README; original group hashes remain and raw identity is truthfully false. The [redaction record](../resources/publication-redactions.json) separately verifies exact paths and before/after SHA values; algorithm files still match. Matching algorithm identity does not prove numerical equivalence across dependency environments.

CPU before/after comparisons run in the same interpreter. CPython `sum(float)` can differ in final bits: original code itself returns `100.0` versus `99.99999999999999` between3.10 and 3.14. Scoring tests preserve original goldens for each summation semantics without changing algorithms or relaxing same-environment JSON comparisons.

Run the full CPU comparison:

```bash
conda env create -f environments/verification.yml
conda activate dojo-cpu-verification
python tools/verify_refactor.py --baseline /absolute/path/to/original-checkout --output /absolute/path/to/new-report
```

The original directory must be separate and match the complete reference source tree; do not compare the current checkout to itself. `test_source_reconstruction.py` is a standalone acceptance program requiring explicit `--source`, not an ordinary unittest import. Reports record this limit.

After actual execution provides numeric and scoring evidence, use:

```bash
python tools/compare_behavior.py --before /absolute/path/to/before-evidence --after /absolute/path/to/after-evidence
```

The tool requires matching checkpoint, input, initialization, configuration, and protocol identities. It compares nonempty NPZ arrays and explicit scores, rejecting NaN/Infinity, empty evidence, and different execution identities. Conclusions cover only supplied evidence.

## Acceptance scope

The agreed [acceptance matrix](../resources/acceptance-matrix.json) covers six methods × four suites,24 combinations with different requirements: Main/Dex/Tac cover training, closed-loop evaluation, and scoring; Real covers deployment/collection software startup, offline data, and training, without scoring or hardware connection. Task registration, source restoration, and short physics checks do not establish complete policy closed loops.

- Main: unified Conda training/evaluation entries are connected; actual six-method before/after training and inference are recorded separately. All80 native CPU preflights across40 tasks completed with identical same-seed random initialization and qpos/qvel/ctrl/time arrays after 1,000 SONIC standing steps. No policy/Isaac/task-score conclusion follows.
- Dex: retain Wuji five-finger's independent action/observation contracts; do not truncate to Main78.
- Tac: five-finger and gripper subsets bind their original tactile contracts and scoring versions separately. Half a subset does not establish all eight tasks passed.
- Real: check original camera/policy/collection entries, offline contracts, and training. Physical control and task success scoring are outside this round.
- StarVLA/OpenWAM: original method archives still require runnable trainer/environment integration; they are not among the six implemented adapters.

No claim is made that every six-method combination passed. Training restoration and tactile/five-finger adaptations still need checks. Necessary historical paths remain until acceptance. See [current acceptance policy](../resources/acceptance-policy.json) for criteria and accepted results.

## Restore the original version

The original Git commit preserves the complete pre-change version. Separate sibling `HumanoidDojo-Benchmark-before-bbe7659.tar` and compressed copies also exist. Server comparisons use separate `side_runs/codex_refactor_20261210/{before,after}` and result directories without overwriting models, data, or experiments.

## Actual execution evidence

Before/after training used the same server, method environment, all 50 actual H10 demonstrations, and seed 42, with two optimizer updates per side. Passes below cover only this scope, not40k convergence, other tasks, or closed-loop success rates.

The user explicitly accepted measured GR00T/FastWAM/XiaomiXR1 differences as comparable to original self-variation for this training comparison. All six methods' H10 training is accepted for this round without rerunning; original strict bit-equality fields and values remain. This does not automatically accept other tasks, long training, or closed loops.

| Method | Strict native training parameter comparison | Actual-weight inference through evaluation adapters |
|---|---|---|
| XR1 | All815 tensors finite and byte-identical; original logged loss matches | Same output and H10 observation, exact30×78 actions |
| Psi0 | All961 tensors finite and byte-identical; original formatted loss matches, not a full-precision scalar | Same output and H10 observation, exact30×78 actions |
| π0.5 | All51 stacked Flax tensors finite and byte-identical; original scalar loss matches | Separate processes differ; wrappers sharing the original sampler match exactly, below |
| GR00T | Behavior accepted (user accepts native variation); bit inequality:1,025/1,030 tensors differ, max0.0001973174512386322; original loss matches | Same output and H10 observation, exact40×78 actions |
| FastWAM | Behavior accepted (user accepts native variation); bit inequality:1,350/1,651 tensors differ, max0.00048828125; original short run has no loss record | Original stride5 contract exact160×78 actions; new stride1 output separately loads and produces finite32×78 actions |
| XiaomiXR1 | Behavior accepted (user accepts native variation); bit inequality:728/1,135 tensors differ, max0.000003814697265625; original short run has no loss record | Actual50 Hz training output exports1,135 BF16 tensors unchanged; same H10 observation gives exact30×78 actions |

Full per-tensor records and environment identities are in [validation/simplification/](../validation/simplification/). GR00T/FastWAM parameters are finite; strict criteria, augmentation, determinism options, optimizers, and trainers were not changed to force acceptance. Original self-repeat controls are separate. GR00T repeats also differ in 1,025/1,030 tensors, max0.00019949628040194511, with identical logged loss; see [original repeats](../validation/simplification/GR00T-original-repeat-comparison.json). This establishes self-variation in that original default case without identifying its cause or changing strict original/new failure records.

FastWAM original repeats differ in 1,351/1,651 tensors with the same max0.00048828125; see [control](../validation/simplification/FastWAM-original-repeat-comparison.json). Before/after T5 caches and global min/max normalization fields actually used by this recipe match. Mean/std differ in final float32 bits but are unused by current min/max normalization, so they do not establish the cause of parameter differences. See [derived input diagnostics](../validation/simplification/FastWAM-derived-input-comparison.json).

XiaomiXR1 original repeats also differ in 728/1,135 tensors, max0.000003814697265625; original/new and original/original normalization match, with no native loss record. See [control](../validation/simplification/XiaomiXR1-original-repeat-comparison.json). All three methods show original default self-variation; strict original/new checks remain failed and numerical causes are not fully determined.

For these short runs, before/after differences are comparable in scale to original self-variation, with no observed additional order-of-magnitude amplification. Nonzero differences alone do not establish broken training. These are maximum absolute parameter differences, not percentages. Without relative errors or repeat distributions, they do not guarantee unaffected long training or closed-loop scores. Identical adapter output from one weight set does not imply equal output from independently trained weights.

π0.5 separate-process original/new inference differs by max0.00254058837890625; original-adapter separate-process repeats differ by about 0.002533 and 0.005969. Wrappers sharing the original model, transforms, and compiled sampler have zero difference. These controls do not identify the cause of independent-process variation or establish strict independent-load equivalence. See [variation controls](../validation/simplification/pi05-native-variation-controls.json) and [shared-wrapper control](../validation/simplification/pi05-shared-wrapper-control.json).

FastWAM contracts are accepted separately: [old stride5 inference](../validation/simplification/FastWAM-stride5-inference-comparison.json) uses actual original 40k weights; [new stride1 reload](../validation/simplification/FastWAM-stride1-reload.json) establishes that the new export bridge loads this output without calling a previously unsupported stride1 path equivalent to the historical adapter.

All80 original data task metadata sets (Main40 × existing30/50 Hz) were checked against original registry text, preserving task_index. The [record](../validation/simplification/Main-training-task-metadata.json) is not80 model training runs.

Full CPU regression passed with zero skips: original repository62/evaluation46 tests, changed repository132/evaluation67 tests, plus data-boundary CLI checks. The [CPU summary](../validation/simplification/cpu-verification.json) makes no full GPU/hardware acceptance claim.

Four actual historical Tac gripper trajectories replayed through the original CPU observer and new scoring entry produced identical original compact result JSON hashes, including success100, failure0, and retained terminal REVIEW cases. See [comparison](../extensions/scoring/validation/gripper-archive-comparison.json). This replays original evidence without a new policy rollout.

Forty physics steps in each of four original frozen Wuji scenes had zero maximum native state/contact-force restoration error. One41-frame dense replay matched online observations. This is a short physics evidence-pipeline check.

Main's stage side channel uses independent diagnostic protocol `installed-main-phase-completion-outcome-tap-v1`, recording original installed observer and repository-locked phase core origins separately. It replaces neither runtime modules nor terminal stop conditions and makes no full ScoringRuntime quality/termination equivalence claim. See the H01 [short physics audit](../extensions/scoring/validation/main-stage-observer-comparison.json).

Additional original Dex/Tac/some Real trainers and dependencies were restored from the server:552 sources/configurations/inventories,153 matching historical code-manifest hashes, the remainder asserting only retrieved original-server byte identity. All12 private-path preparations (four methods × three suites) passed in actual method Conda interpreters, plus two path-binding semantics tests. The [record](../validation/simplification/native-v4-materialization.json) explicitly excludes model imports, GPU computation, and training. See [restoration guide](../portable/conda_training/specialized/native_v4/README.md) and per-file provenance; source restoration does not establish new environment, training, or robot acceptance.

See [REAL.md](REAL.md) for SSH synchronization checks against remote main.


## Additional software and specialized-suite checks

- Actual fresh shared-simulator Conda installation passed:17 derived wheels from original CP311/ONNX Runtime fab30a4 retain6,211 original files; original 1,000-step SONIC values match byte for byte. The derived ZIP was not yet uploaded; see [installation evidence](../validation/simplification/simulator-provisioning.json).
- Original/new Wuji104 SONIC ran150 controls per task across four tasks,12,000 physics steps per side. All14 array categories matched elementwise in the same original ORT/NumPy CPU environment, not VLA/renderer/task SR. See [control evidence](../validation/simplification/wuji104-sonic-cpu.json).
- Original state/observation/scoring interface comparisons passed for 80 frozen five-finger and 80 gripper cases; see respective compact reports. They do not replace actual policy closed loops.
- All16 actual Conda CPU import/data prechecks (four methods × Dex five-finger/Tac five-finger/Tac gripper/Real) passed. Original XR1/Psi0 post-DiT four groups passed eight validate/loader checks with matching default statistics. No neural training conclusion follows.
- Original/new GR00T Dex five-finger two-update training completed with matching logged loss and all 1,031 tensors finite, max parameter difference5.960464477539063e-8. Strict bit inequality remains. Full native checkpoint/processor reload passed without implying policy inference or task success.
- Real four-task200 episodes/187,929 frames/all 200 videos passed;424 source files match frozen inventory and 1,009 original/new conversion outputs match. Original collection CLI/camera imports, deployment safe check, and existing original Psi0 40k localhost health/info loading comparisons passed. See [software](../validation/simplification/real-software-startup.json) and [data](../validation/simplification/real-fourtask-offline-data.json).
- Original Psi0 Real V3 separate Conda entry,25 job sources,105 shared sources, and 630 raw SHA values were checked. This preserves the 160-episode recipe without claiming retraining on current V4's200 episodes passed.
- Further audit identified native-v4 Real `BeijingXR1` as XR1, with complete state 46/action 78/30 Hz/h30/200-episode trainer and actual 40k output being reconnected. The earlier conclusion of no complete XR1 Real implementation based only on old RealPsi was inaccurate. New Real43 CPU checks, strict815-tensor pretrained loading, four-task loss/actions, and one original loss.backward passed, but are an explicit extension, not original Real46 behavior evidence or a recipe replacement.

GR00T Tac five-finger subsequently completed50 updates per original/new side and a same-protocol original repeat.537/1,049 tensors differed, both max0.0001220703125, with matching logged loss. All eight-rank tactile-gradient, FP32-master, and visible-BF16-update assertions remained and passed. This limited short check is accepted against same-protocol native variation; strict equality remains false. After strict full 1,049-tensor/processor reload,20 native predictions on actual nonzero-contact observations across four tasks were finite; actual/repeats and both-hand masked/zero-masked matched, while actual/zero-touch actions visibly differed. See [variation control](../validation/simplification/GR00T-Tac-fivefinger-native-variation-control.json) and [actual action validation](../validation/simplification/GR00T-Tac-fivefinger-native-prediction-v1.json). This does not accept Tac gripper, formal40k, or policy closed loops.

Main180-second episodes with actual rendering, inference, and original scoring are being checked per method. [XR1](../validation/simplification/XR1-Main-H10-closed-loop-comparison.json), [Psi0](../validation/simplification/Psi0-Main-H10-closed-loop-comparison.json), and [GR00T](../validation/simplification/GR00T-Main-H10-closed-loop-comparison.json) original/new comparisons completed:900 VLA calls/9,000 controls/90,000 scored physics steps per side, original FAILURE and auxiliary stage score0 throughout, with exact complete snapshot CLI replays. Models are actual short-training outputs, formal_denominator=0, not formal model scores or all-task acceptance.

FastWAM old stride5 original 40k weights completed [original/new 180-second episodes](../validation/simplification/FastWAM-stride5-Main-H10-closed-loop-comparison.json), both original REVIEW with success=null, but auxiliary stage scores42.857142857 versus0, `phase_score_equivalence_passed=false`. [Full900-call same-input replay](../validation/simplification/FastWAM-stride5-900-input-sequence-replay-comparison.json) reset each side only once: all 900×160×78 actions matched byte for byte and matched original saved actions, max/RMS0. Another [original 180-second repeat](../validation/simplification/FastWAM-stride5-Main-H10-original-repeat-control.json) returned FAILURE/stage0, demonstrating original terminal/stage variation. This does not make independent-episode score equality true or establish general statistical equivalence/a unique cause. Some original/new [physical-unit differences](../validation/simplification/FastWAM-stride5-Main-H10-original-repeat-physical-comparison.json) still exceed original/original controls.

The actual two-update output separately completed a new-stride1 [180-second episode](../validation/simplification/FastWAM-stride1-Main-H10-native-trained-episode.json):900 finite32×78 chunks, original FAILURE, stage0, matching independent CLI replay. This checks new-weight loading and closed-loop integration, not historical stride5 comparison acceptance or task success.

Independent PathTracing processes produce different RGB from identical initial states; full trajectories are not bit-identical. XR1 also ran a same-protocol original 180-second repeat, recording joint angle, velocity, torque, and base position differences in physical units. Original/new differences are comparable to original/original controls, but some maxima/individual RMS values are higher; no repeated distributions or preset trajectory tolerance acceptance were performed. See [repeat control](../validation/simplification/XR1-Main-H10-original-repeat-physical-comparison.json). Fixed-observation adapter comparisons and independent closed loops are separate; matching failures do not imply equivalent trajectories.

Comparisons retain identical native physics/render workers, checkpoints, initialization, seed, protocols, and Python environments. Explicit SSH byte forwarding connects the remote policy to local RTX. This checks policy source migration, not complete backend equivalence of original Docker images and new environments. Full-suite acceptance remains incomplete; see [acceptance records](ACCEPTANCE.md) for recent short checks, limits, and original failures.

Fixed input acquisition and initial weight conversion have separate [acquisition](../validation/simplification/fixed-model-input-acquisition.json) and [conversion](../validation/simplification/original-initial-weight-preparation.json) evidence. Original FastWAM's820 BF16 backbone tensors and original Xiaomi's1,135 zero-expanded tensors, including output SHA values, match old training inputs without random replacements. Package builds, original identities, CPU ABI, and GPU model execution are recorded separately; matching file SHA values does not establish training acceptance for all six new environments.
