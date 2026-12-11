# Dex / Tac original neural policy sources

`policy_reference/` restores 40 original policy/helper/prompt files (295,780
bytes), with exact source paths and SHA-256 in `provenance.json`. It excludes
weights, scenes, rollout data and the old launch/queue/SSH/DDS scripts. Original
source files are unchanged; upstream model code and licenses remain in the
corresponding original model source or `portable/conda_training/specialized/`.
The local project scripts did not provide a separate license file. This notice
does not relicense their upstream dependencies.

Use the chosen model's Conda Python to inspect a profile without loading model
libraries or allocating a GPU:

```bash
/absolute/path/to/conda/env/bin/python -I -B runtime/suites/dex_tac/native_policy.py \
  --profile FastWAM-wuji-tac \
  --resources /absolute/path/to/original/profile/resources
```

The resource root has the original profile topology: `model/`, `source/` and,
for FastWAM, `text/`. XR1/Psi0 instead use `code/`, `processor/` and an explicit
model directory. `source_resources` in the provenance lists the original local
paths as references. Presence checks do not prove complete weights or a valid
environment. No resource download or substitution runs automatically.

For actual loading, prepare a private resource directory with explicit symlinks
to the original `model`, `source`, `text`, `code` or `processor` resources. Keep
its writable `cache/` private. FastWAM also expects the original relative sibling
`../realrobot_fastwam_machingV2_40000_20261206/assets`; that alias must point to
the original VAE/tokenizer assets and is listed in the provenance. Use `-I -B`
when running the selected Conda Python so imports do not create bytecode in
the external source trees.

`native_policy.load(profile, resources, task, model_dir=..., device=...)` is a
small path binding that returns the original policy object and its unchanged
`infer` API. Calling it loads model dependencies and may allocate GPU memory.
It leaves normalization, tokenization, random sampling, flow steps, tactile
heads and action ordering in the original implementation. It provides no
controller, renderer, trial scheduler or inference seed policy. Run one profile
per process; use the original `trial_plan.seed_generators` and, where applicable,
pi05 `reseed` or Psi0 previous-chunk/RTC arguments in an actual serving process.

| Sources | Original neural input/output and limits |
| --- | --- |
| XR1 Wuji | state 72 / action 104 / horizon 30, 50 Hz; all four tasks; tactile mode from checkpoint |
| Psi0 Wuji | state 72 / action 104 / horizon 64, policy30 Hz; all four tasks; original 8-step sampler and test-time RTC |
| pi05 Wuji noTac / Tac | state 72 / action 104 / horizon 16, 50 Hz; original constructor fixes the S04/COFFEE prompt |
| FastWAM Wuji noTac / Tac | state 72 / action 104 / horizon 32, 50 Hz; `infer` accepts original training task index; original live script selects index3 |
| pi05 / FastWAM gripper noTac / Tac | state 46 / action 78, 50 Hz; original profiles target historical R06 |
| XiaomiXR1 gripper noTac / Tac | state 46 / action 78 / horizon 30, 30 Hz; original profiles target historical R06 |

The original pi05/FastWAM/Xiaomi profiles load their original step 40000 layouts.
Their strict checks remain active. Loading a newly produced checkpoint or
changing a fixed prompt needs a separately checked adapter; this inventory does
not certify that operation. GR00T's original Wuji noTac official server was
located separately, while the tactile extension must be installed before
loading weights. XiaomiXR1 Wuji serving has not yet been established. Gripper
code cannot substitute for Wuji104 by truncating or padding actions.

Public frozen scenes and scoring stay separate. Wuji uses the existing
`runtime/scene-bundles/fivefinger-render-control` state 72/action 104 controller,
80 frozen cases and **Isaac Sim 5.1.0** training-view renderer. Its public MJB
hashes differ from the old five-trial policy profiles; those old MJBs are not
installed by this directory. Gripper historical R06 labels must be resolved
through the explicit task registry. Original terminal outcomes and stage scores
remain distinct protocols.

The CPU all-case reports check all 80 Wuji and all 80 gripper case identities,
state/measurement availability and observer nonmutation. Gripper additionally
compares the unchanged original archive finalizer with the new scoring CLI on
all 80 observations. These are one uncontrolled physics step per case. They do
not certify policy inference, SONIC settling, rendered images or task success:

- `extensions/scoring/validation/wuji-all80-cases.json`
- `extensions/scoring/validation/gripper-all80-cases.json`

No six-model/all-task closed-loop acceptance claim is made by this source
recovery or by the `native_policy.py` presence check.

## Native Conda Wuji104 entry

The new entry is `tools/evaluate_suite.py`, separate from Main's `evaluate.py`.
It preserves state 72, SONIC latent64 + Wuji40 actions, 50 Hz control, and
20 one-millisecond physics steps per control step. Original `control_runtime.py`, Isaac 5.1 training-view renderer,
policy `infer`, and stage-scoring sources are unchanged. This entry starts no Docker, DDS, or physical robot.

Available native profiles follow; weights must use their original complete step 40000 layouts:

| Profile | Tasks | Inputs and execution |
| --- | --- | --- |
| `XR1-wuji` | S01–S04 | Touch determined by checkpoint; horizon 30, original replanning every 12 control steps |
| `Psi0-wuji` | S01–S04 | Touch determined by checkpoint; horizon 64, original 30 Hz / RTC / replanning every 25 control steps |
| `Psi0-wuji-postdit` | S01–S04, Tac | Original 979-tensor post-DiT output; horizon 64, original 30 Hz / RTC / replanning every 25 control steps |
| `FastWAM-wuji-noTac` / `FastWAM-wuji-tac` | S01–S04 | Strict four-task prompt/index checks; execute all 32 rows, then hold the last action while waiting |
| `pi05-wuji-noTac` / `pi05-wuji-tac` | S04 only | Original fixed COFFEE prompt; execute all 16 rows, then hold the last action |
| `pi05-wuji-fourtask-noTac` / `pi05-wuji-fourtask-tac` | S01–S04 | New explicit four-task prompt binding; reuses original S04 class and h16 queue |

`--suite dex` requires no-touch weights; `--suite tac` requires original tactile weights.
These historical profiles do not automatically support GR00T/Xiaomi Wuji, gripper, or new checkpoint formats.
Do not rename short training outputs or place them in step 40000 paths to impersonate original profiles. GR00T native-v4
outputs use the separate new profile below.
Entry wiring is complete; **full actual VLA closed loops and before/after migration comparisons still require acceptance**.

First create a separate CPU simulation/scoring environment from the repository root and compile the original snapshot reader:

```bash
python3 tools/setup_wuji_evaluation.py
./envs/eval-wuji/bin/python -I -B extensions/scoring/build_native.py \
  --output "$PWD/runs/my-wuji-native"
```

The installer uses the 21 versions and wheel SHA values in the original cp311 `requirements.lock`,
including NumPy1.26.0, ORT1.21.0, and MuJoCo3.3.1, plus zstandard for dense trajectories.
The original lock does not specify a Python patch version; installation records the actual version.
Main's simulation environment and the six model Conda environments are unchanged.

Then explicitly provide three read-only resource directories:

- `SCENES`: unpacked and assembled `fivefinger-cpu/bundle`, containing four models, 80 initial states, meshes, and tactile contracts.
- `RENDER_BUNDLE`: assembled `fivefinger-render-control/bundle`, containing original USD, textures, camera/profile, and visualization meshes.
- `SONIC_ROOT`: original SONIC root with `gear_sonic_deploy/policy/release/model_encoder.onnx` and `model_decoder.onnx`; SHA values must match `DELIVERY.json`.

The ordinary workflow uses the original fixed bank. Download the immutable original version and safely assemble it into a fresh directory outside the repository:

```bash
ASSETS=/path/to/assets-outside-repository
python3 -I -B tools/prepare_wuji_scenes.py download \
  --token-file /private/path/hf-token \
  --output "$ASSETS/cpu-fixed-download"
python3 -I -B tools/prepare_wuji_scenes.py prepare \
  --archive "$ASSETS/cpu-fixed-download/fivefinger-cpu.tar.gz" \
  --output "$ASSETS/cpu-fixed"
```

The private token argument is a file path, not token text; omit it for public access.
Downloads pin HF revision `b2ba8695bb72b1552d02c438b3d5685657590fc2`,
archive SHA `d6d488a8312d5b9939e53696b7914d158b6800fd5d3ea48ad6902cac4f069c85`.
The assembler checks all 868 files and original fixed `DELIVERY.json`. Seven Python files must
match the Git-frozen code byte for byte and are copied from Git; unchecked archive code is never executed.
Original task inventories, NPZ, and metadata preserve their bytes. New HF initial states do not become the old bank.

For render resource download and assembly, see
[scene installation](../../../docs/SCENE-ASSET-INSTALLATION.md). Obtain SONIC dependencies with
`python3 -I -B tools/fetch_scene_dependencies.py --bundle fivefinger-render-control --output /absolute/new-directory`;
the resulting `sonic/` is `SONIC_ROOT`. This does not download or replace VLA weights.

**Two initial-state versions exist; choose explicitly and never combine their statistics.** The default `fixed-delivery`
corresponds to original `runtime/scene-bundles/fivefinger-cpu/DELIVERY.json` and earlier 80-case acceptance.
For resources assembled from current public HF assets, select `english-assets`.
The 20 S04 states have actual floating-base position/orientation differences; identical MJB files do not imply identical initialization.
Original states, inventories, and scores are not transcoded or rehashed. Rescoring must use the recorded version.
See `validation/simplification/wuji-initial-state-banks.json` for differences.

First run a CPU check without VLA or rendering. It executes two actual SONIC controls and records 40 physics steps,
then ends as original `interrupted/invalid`, excluded from SR:

```bash
SCENES="$ASSETS/cpu-fixed/bundle"
RENDER_BUNDLE=/path/to/assembled/fivefinger-render-control/bundle
SONIC_ROOT=/path/to/downloaded-dependencies/sonic
./envs/eval-wuji/bin/python -I -B tools/evaluate_suite.py control-preflight \
  --suite dex --task S04 --trial 0 --initial-state-version fixed-delivery \
  --scenes "$SCENES" --render-bundle "$RENDER_BUNDLE" --sonic "$SONIC_ROOT" \
  --sim-python "$PWD/envs/eval-wuji/bin/python" \
  --native-library "$PWD/runs/my-wuji-native/libphysics_snapshot.so" \
  --ticks 2 --output "$PWD/runs/my-wuji-cpu"

./envs/eval-wuji/bin/python -I -B tools/evaluate_suite.py score \
  --archive "$PWD/runs/my-wuji-cpu" --initial-state-version fixed-delivery \
  --native-library "$PWD/runs/my-wuji-native/libphysics_snapshot.so" \
  --output "$PWD/runs/my-wuji-cpu-rescore"
```

Actual model runs use the selected method's Conda Python and an existing Isaac 5.1 Python.
For example, original FastWAM no-touch S04:

```bash
python3 -I -B tools/evaluate_suite.py run \
  --suite dex --profile FastWAM-wuji-noTac --task S04 --trial 0 \
  --initial-state-version fixed-delivery \
  --resources /path/to/original-complete-fastwam-profile-resources \
  --policy-python "$PWD/envs/fastwam/bin/python" --policy-gpu 0 \
  --renderer-python /path/to/isaac5.1/bin/python --renderer-gpu 1 \
  --renderer-runtime "$PWD/portable/xr1_h01/runtime-template/runtime/xr1-741/active" \
  --scenes "$SCENES" --render-bundle "$RENDER_BUNDLE" --sonic "$SONIC_ROOT" \
  --sim-python "$PWD/envs/eval-wuji/bin/python" \
  --native-library "$PWD/runs/my-wuji-native/libphysics_snapshot.so" \
  --output "$PWD/runs/my-wuji-policy"
```

Set GPU indices to actual devices and reserve sufficient model/renderer memory. XR1/Psi0
also require `--checkpoint /path/to/actual-complete-checkpoint`. `--prepare-only` only checks/prepares private
directories, without model loading or renderer startup; use another fresh output for actual execution.
Original resource code/weights use read-only path aliases; writable JAX and other caches go into the new output.
`--external-policy-socket` replaces `--policy-python` to connect a separately started compatible
`policy_worker.py --plan ... --socket ...`. It does not automatically SSH or change remote resources.

Every run preserves `plan.json`, per-process logs, `rollout.json`, native
`stage-score.json`, and `trajectory/` without dropped physics steps. Dense trajectories need additional disk space.
`score` checks initial-state version, file digests, all continuous physics steps, and live/replay agreement
of original stage scores (excluding only random episode UUID). It does not convert old terminal-only criteria into stage success rates.
The new entry currently reports `formal_denominator=0`, explicitly pending full closed-loop acceptance.

Advanced: to evaluate new English initial states explicitly, pass
`--initial-state-version english-assets` to both `download` and `prepare`; the archive is `fivefinger-cpu-assets.tar.gz`.
Run and rescore with explicit `english-assets` and its separate assembled directory; do not combine with fixed
results. Neither option automatically falls back to the other.

## New GR00T native-v4 training outputs

`GR00T-native-v4-wuji` accepts `native/final_model` from this repository's native-v4 training.
Here `--resources` is the **training output root**, retaining `launch-plan.json`,
`environment.json`, `source/materialization.json`, path-bound original sources, and `native/result.json`.
Actual saved steps are read and checked from `native/result.json.step`; a 40,000-step target does not relabel an actual step-50 output.

First use the same GR00T Conda Python as training for a CPU check without ML imports:

```bash
GROOT_PY="$PWD/envs/gr00t/bin/python"
TRAIN_RUN=/path/to/your-native-v4-training-output
"$GROOT_PY" -I -B runtime/suites/dex_tac/native_groot.py \
  --training-run "$TRAIN_RUN" --checkpoint "$TRAIN_RUN/native/final_model" \
  --step 50 --suite tac --output /absolute/new-directory/native-gr00t-admission.json
```

This verifies original OLD source files and path-only AST/hash changes, saved processor,
state 72/action 104 slices, h64, normalization fields, every safetensors header/shard/index, and SHA values.
It imports no Torch, builds no model, and uses no GPU; it cannot replace strict loading or neural inference.
The actual worker calls verified `groot_inference.py`, installs the original tactile head, and strictly restores all
parameters, preserving original processor.eval, saved sampling count, BF16 precision, and action denormalization.

The original S02 noTac record uses a 20261123 model, 24-frame asynchronous replanning, and different image settings.
It does not establish native-v4 Tac runtime equivalence. The new profile therefore requires explicit
`--execution h64-queue-hold-50hz`: execute all 64 action rows at 50 Hz; when the queue ends,
obtain a fresh observation and hold the last row during inference. This is **new scheduling support**,
not reproduction of historical S02/Tac timing or formal SR. Historical profile execution remains unchanged.

```bash
python3 -I -B tools/evaluate_suite.py run \
  --suite tac --profile GR00T-native-v4-wuji --task S01 --trial 0 \
  --resources "$TRAIN_RUN" --checkpoint "$TRAIN_RUN/native/final_model" \
  --checkpoint-step 50 --execution h64-queue-hold-50hz \
  --policy-python "$GROOT_PY" --policy-gpu 0 \
  --renderer-python /path/to/isaac5.1/bin/python --renderer-gpu 1 \
  --renderer-runtime "$PWD/portable/xr1_h01/runtime-template/runtime/xr1-741/active" \
  --initial-state-version fixed-delivery \
  --scenes "$SCENES" --render-bundle "$RENDER_BUNDLE" --sonic "$SONIC_ROOT" \
  --sim-python "$PWD/envs/eval-wuji/bin/python" \
  --native-library "$PWD/runs/my-wuji-native/libphysics_snapshot.so" \
  --output "$PWD/runs/my-native-gr00t"
```

Use the actual saved step. `--suite dex` requires a native no-touch output; Tac models are not
Dex. `--prepare-only` only checks resources and CPU contracts, without starting a model or renderer.
Reports preserve actual steps, saved-weight SHA values, original inference configuration, and new execution schedule,
without labeling short training outputs as step 40,000.

For remote inference, generate CPU admission JSON on the policy machine with the same `native_groot.py`,
then explicitly supply local `--native-admission /path/to/copied-admission.json --external-policy-socket /local/forwarded-socket`,
omitting local `--resources/--checkpoint/--policy-python`. The external worker uses
`policy_worker.py --plan /policy-machine/plan.json --socket /policy-machine/socket`. Its plan supplies this section's
profile, suite, task, actual checkpoint_step, execution, and policy-side resources/checkpoint.
The local handshake also checks the worker's complete strict loading, weight/configuration SHA values, actual steps, and schedule.
These arguments do not automatically SSH, acquire a remote GPU, or replace models.

Separate evidence already covers 20 actual neural forwards across four contact observations and real/zero/missing
touch controls. New wiring references that evidence without presenting repeated work as a new pass. Full VLA→renderer→
SONIC→scoring remains pending separately. This Wuji profile does not replace training/inference adaptations for
Xiaomi Wuji, Tac gripper, or XR1/Psi0 gripper.

### Original Xiaomi native-v4 Wuji no-touch outputs

`XiaomiXR1-native-v4-wuji-noTac` is a separate new profile accepting only complete Dex/noTac
state 72/action 104/h30/30 Hz outputs. Do not truncate or pad the old R06 46/78 model.
checkpoint-step reads actual result/integrity, such as the checked step 2; target 40000 is recorded separately.
CPU admission in the original model Conda checks 110 path-bound sources, saved tensor metadata, original four-task
state/action joint_names, prompt order, and complete normalization. It imports Torch for CPU mmap metadata
but does not construct a model, initialize CUDA, or run neural forward; full strict reload remains separate.

The actual worker reuses the independently verified original OLD loader in `native_v4/xiaomi_inference.py`:
construct the full model from saved cfg, strictly load 1,135 BF16 tensors, and use original oneRGB processor/resize/quantile,
original five-step generate, and saved per-step mean/std denormalization, without extra normalization or future demonstration actions.

Use the previous complete run command, replacing:

```bash
--profile XiaomiXR1-native-v4-wuji-noTac --suite dex \
--checkpoint-step 2 --execution h30-native30hz-queue-hold50hz \
--resources /absolute/path/to/native-training-run \
--policy-python /absolute/path/to/xiaomixr1/bin/python
```

This explicit new schedule holds 30 native 30 Hz rows across 50 control ticks at 50 Hz, using
`row=floor(control_tick*30/50)`, retaining row29 and holding it while awaiting the next chunk,
without interpolation or altered action values. It does not establish equivalence to old R06/unknown Wu timing or formal SR reproduction.
Existing step 2 evidence from eight neural forwards is referenced separately, not counted as new closed-loop acceptance.
Full VLA/renderer/control/scoring still needs an independent execution window.

### Original XR1/Psi0 Wu implementation sources

These two historical profiles now pin the repository's per-file hash-verified original implementations in
`portable/conda_training/specialized/postdit/inference_source/`.
Psi0 Wu core differs from Main and is not interchangeable. All 215 code/license files are preserved;
weights and original processors remain explicit external resources. First prepare paths without model imports or GPU use:

```bash
python portable/conda_training/specialized/postdit/inference_source/prepare.py \
  --model XR1 --processor /absolute/path/to/checkpoint-original-training-processor \
  --output /absolute/path/to/new-xr1-wu-resources
```

Pass that output as `--resources` and the original model path separately as checkpoint. Do not substitute another
method's processor. Path preparation does not establish loading/inference acceptance; the historical profile's actual 40,000-step and
complete weight-layout restrictions remain. Old Psi0 concat and later post-DiT outputs cannot be interchanged by ignoring extra keys.
Frozen XR policy's original tasks.json contains only ODEN. The new binding retains that complete original entry
and adds only S02/S03/COFFEE prompt fields from original r02 four-task configuration, recording source SHA and binding version in policy identity.
r02's ODEN, scenes, reset, and model_sha are not substituted into the current public initial-state bank.
Added prompts may retain original Chinese; the archive records actual model_prompt separately from benchmark task descriptions,
without claiming complete historical runtime equivalence for the three previously unconfigured tasks.

### Original Psi0 post-DiT training outputs

`Psi0-wuji-postdit` specifically accepts complete 979-tensor original post-DiT outputs, incompatible with
the old `Psi0-wuji` concat loader. This separate profile pins actual step 40000, state 72/action 104,
h64/30 Hz, original eight-step sampling, and RTC/25-control-tick timing without changing old 961/noTac or 971/concat code.
It uses original 29-pin `70eb19...` core, eight fusion tensors, four original English prompts and matching CLIP caches,
preserving actual touch and per-hand presence semantics. Only Tac is supported; unknown steps/different layouts are rejected.

Prepare separate source resources and a model path view; both commands only verify/create private paths without starting models:

```bash
python portable/conda_training/specialized/postdit/inference_source/prepare.py \
  --model Psi0 --variant postdit --processor /absolute/path/to/original-psi0-processor \
  --output /absolute/path/to/new-psi0-postdit-resources
python runtime/suites/dex_tac/native_policy.py \
  --profile Psi0-wuji-postdit --resources /absolute/path/to/new-psi0-postdit-resources \
  --prepare-model-view --training-run /absolute/path/to/original-training-output/train \
  --clip /absolute/path/to/original-training/clip.pt --output /absolute/path/to/new-psi0-postdit-model-view
```

`training-run` must contain actual `checkpoints/ckpt_40000` and the original asset verification inventory.
Then use the previous complete run command with
`--profile Psi0-wuji-postdit --suite tac --checkpoint-step 40000`,
`--resources` pointing to new resources, `--checkpoint` to the new model view,
and `--policy-python` to Psi0's own Conda. Original flow sampling, normalization, and RTC arguments pass through without retraining or weight conversion.
The worker rechecks all 979 strictly restored tensors and original core/prompt SHA values; reports retain actual model_prompt and loading audits.
Original evidence from 20 four-task forwards and five public API modes matching direct-call SHA values is an independent neural check,
not full renderer/control/scoring acceptance of this new launcher, and adds no RTC neural equivalence experiment.

### Explicit four-task π0.5 prompt integration

Historical `pi05-wuji-noTac` / `pi05-wuji-tac` entries remain restricted to S04.
For outputs jointly trained on all four original tasks, select separate
`pi05-wuji-fourtask-noTac` (Dex) or `pi05-wuji-fourtask-tac` (Tac).
The new entry verifies saved `model/input_meta/tasks.jsonl` four-task order and prompts against frozen descriptions,
changes only the original S04 class prompt to the selected task, and retains the complete original 40,000-step loader, sampling/normalization, and h16 queue.
Prompt integration is new support, not proof of historical runtime equivalence for S01–S03.
Unknown prompts and short training outputs are rejected. Four-task CPU contract checks passed; actual four-task closed loops need separate acceptance.

### Your own Dex/Tac model

`Custom-wuji` with `--adapter-config` and explicit `custom-queue-hold-50hz` reuses
original five-finger scenes/control/scoring. Templates and contracts are in `examples/custom_policy/suites/README.md`.
Gripper uses separate `tools/evaluate_suite.py gripper`; replacing 104 dimensions with Main78 does not make entries interchangeable.
All custom interface tests cover CPU sockets/array contracts; templates reject placeholder inference.
