# Original Tac gripper physics pipeline

Gripper independently uses state 46, action 78 (SONIC64 + seven Dex3 values per hand), and 66 tactile values.
Public tasks `I01/H05/O03/R06` bind to original run IDs `I01/H04/O02/R05` respectively.
Original physics runs at 500 Hz, with 10 physics steps per control at 50 Hz.

## Prepare Conda and pinned resources

Follow the [root installation guide](../../../README.md) for model Conda, `eval-sim`, `eval-isaac`,
original XR1 reference runtime, and Full40 scene download/assembly. Gripper uses Main's original CPU environment,
not five-finger's ORT1.21 environment. Run these commands from the repository root, keeping resources/outputs outside it;
set `DOJO_EVAL_HOME` to the actual absolute path of assembled resources:

```bash
export PROJECT="$PWD"
export DOJO_EVAL_HOME=/path/to/evaluation-resources-outside-repository
export SIM_PYTHON="$PROJECT/envs/eval-sim/bin/python"
export ISAAC_PYTHON="$PROJECT/envs/eval-isaac/bin/python"
export SONIC_ROOT="$DOJO_EVAL_HOME/xr1-runtime/runtime/h01-eval/assets/sonic"
export GRIPPER_SCENES="$DOJO_EVAL_HOME/gripper-prepared/scenes"
export GRIPPER_SCENE_BUNDLE="$DOJO_EVAL_HOME/full40/bundle"
export CAPTURE_CONFIG="$DOJO_EVAL_HOME/xr1-runtime/runtime/xr1-741/deployment/config.json"

# This separate configuration prepares original frozen models and 20 initial states for four public tasks without overwriting Main configuration.
python3 -I -B evaluate.py configure --backend conda \
  --config "$DOJO_EVAL_HOME/gripper-local.json" \
  --reference-runtime "$DOJO_EVAL_HOME/xr1-runtime" \
  --scene-bundle "$DOJO_EVAL_HOME/full40" \
  --workspace "$DOJO_EVAL_HOME/gripper-prepared" \
  --sim-python "$SIM_PYTHON" --isaac-python "$ISAAC_PYTHON" --gpu 0
python3 -I -B evaluate.py prepare --config "$DOJO_EVAL_HOME/gripper-local.json" \
  --tasks I01 H05 O03 R06
"$SIM_PYTHON" -I -B extensions/scoring/build_native.py \
  --output "$DOJO_EVAL_HOME/gripper-scoring-native"
export GRIPPER_NATIVE="$DOJO_EVAL_HOME/gripper-scoring-native/libphysics_snapshot.so"
```

First-time sim installation requires the original pinned wheelhouse ZIP; see download location and SHA in
[sim installation](../../../environments/conda/sim/README.md). Installation, CPU control,
strict model loading, and formal closed loops have separate acceptance. Preparation commands start no GPU or policy service.

`runtime.py` verifies and copies 773 CPU sources using the original Full40 manifest into a new directory, calling
original `full40.environment/control_step`, `SonicAdapter`, encoder, and decoder.
Supply original assembled scenes and SONIC root; the code neither reads Docker nor connects a robot.
Use Full40's matching simulation Conda Python. Actual CPU comparisons used original
ORT1.32.0, NumPy2.2.5, and MuJoCo3.3.1; this does not validate the five-finger ORT1.21 environment.

`tactile.py` preserves original R06 `refresh_tactile` and explicit dependencies byte for byte, selecting
the original method via AST. It reads actual `data.contact`, original `SimTaxels.locate`, and contact margin
minus distance, divides by original 0.015 m, clips to [0,1], and losslessly packs `[2,1,3,11]`.
Each hand has 33 values; presence indicates each hand sensor's availability. Zero contact remains present.
The method has no `mj_forward/mj_step` and changes no physics, control, or model; force cannot replace contact depth.
`reference/provenance.json` records per-file SHA values for original local/server snapshots;
`historical_manifest_pin=false` explicitly means there is no additional historical release inventory endorsement, not a claimed version match.

Run actual CPU checks below with a fresh output outside code/resource trees:

```bash
"$SIM_PYTHON" -I -B runtime/suites/gripper/check_physics.py \
  --mode control-worker --reference-root "$PWD" \
  --scenes /absolute/path/full40-prepared/scenes \
  --sonic /absolute/path/GR00T-WholeBodyControl \
  --native-library /absolute/path/libphysics_snapshot.so \
  --output /absolute/path/new-gripper-cpu-output
```

Trial0 of all four tasks completed 150 control ticks / 1,500 physics steps each; 13 array types matched byte for byte
before/after in the same original CPU environment, with actual responses in both hands. Read-only touch checks covered four original trajectories:
I01/O02 had positive contact; selected failed H04/R05 trajectories had no hand contact, preserving their all-zero values.
See `validation/simplification/gripper-contact66-control-cpu.json`.
These control/observation checks do not establish a new VLA→RTX→control→scoring closed loop.
The new entry also integrated per-physics-step CPU archives and independent stage scoring for four tasks; original R05 has one actual RTX
frame check. Neither replaces neural closed-loop acceptance.

**Training order must match explicitly.** Control state 46 is body29, left DDS thumb-first7,
right DDS thumb-first7, gravity3. Original native training data may be index-first; each model must convert with
saved joint_names before its original normalization. action 78 always retains original thumb-first hand targets.

Three historical R06 outputs actually have `names=None` in `input_meta/info.json`.
For verified saved-info/modality SHA values only, `reference/training_state_binding.json` supplies reliable state order
from original FrozenScene preflight training_info; original metadata is not rewritten.
That old preflight metadata still labels `action.names` index-first, unlike the actual original DDS contract.
Actions follow original FrozenScene `action_names/action_to_state_hand` and Full40 `HAND_NAMES`;
do not reorder again using the stale label. Other unknown models must explicitly declare state/action order through a custom
adapter. Dimensions46/78 or `names=None` alone do not trigger guessing.

Original gripper scoring uses `gripper-archive-phase-completion-v1-20261203`, with source/rule bindings in
`extensions/scoring/gripper-protocol.json`; it does not call Main rubrics or five-finger scorers.
Comparisons of 80 initial states and 3,221 original archived observations do not replace new neural closed-loop acceptance.
Real has no scoring scope.

The complete entry is `tools/evaluate_suite.py gripper`, running entirely with explicit Conda Python.
`profiles` lists new pi05/FastWAM/XiaomiXR1 four-task shims. Historical R06 neural sources are unchanged; the new layer
checks saved four-task prompt order, reorders state by saved 43-joint names, then calls original normalization,
sampling, and full actions. Original loaders still require actual step 40000; short outputs cannot be renamed to qualify.
Profile wiring is complete; actual strict loading and full closed loops still need per-method acceptance.
Original GR00T gripper exports use the separate profile below. Added XR1/Psi0 tactile models require their own adapters,
and cannot automatically use these R06 profiles.

Original saved `task_index` order is `H05, I01, O03, R06`, different from display order.
The new worker matches actual saved prompts to frozen public tasks, preserving original training indices;
FastWAM text contexts use those indices too. Training metadata is neither reordered nor rewritten.

The new shim reuses original collect's synchronous loop: two seconds of SONIC standing preparation, original SharedObservation.rgb
(including original mj_forward), state/touch reads, full-chunk prediction, and original control_actions preserving
native 30/50 Hz action timebases, replanning after every 10 controls at 50 Hz.
Missing original `gripper_observation.py` is recorded in release/OMITTED.json with SHA
`bd11e85c8105f680ed171874a635f9688dcdc760a5475fa230ad1255ef0be3f3`;
The current R06 observation shim is added support, not claimed byte equivalence to that missing file.

Default scoring selects original archived 12 Hz physics steps `0,42,83,125,…` (round half up),
plus extra off-grid terminal frames. This is the actual original observer cadence, not merely video frame rate.
`--score-cadence fullrate-capture20hz` explicitly selects new observation timing and cannot be mixed with original 12 Hz results.
All physics steps are archived. An independent CPU process loads 32 original physics dependencies and the original scorer,
producing `stage-evidence/observations.jsonl` and `stage-score.json` for replay with the standard score CLI.
The current same-named Main observer is not a fallback. Original terminal protocols and stage scores remain separate.

```bash
python tools/evaluate_suite.py gripper profiles

# Actual model closed loop; this shows the new pi05 profile. Query profiles for the others.
python tools/evaluate_suite.py gripper run \
  --profile pi05-gripper-fourtask-shim --checkpoint-step 40000 --task R06 \
  --resources /absolute/path/original-pi05-r06-policy-resources \
  --scenes /absolute/path/full40-prepared/scenes \
  --scene-bundle /absolute/path/full40-render-control/bundle \
  --sonic /absolute/path/GR00T-WholeBodyControl \
  --capture-config /absolute/path/original-capture-config.json \
  --sim-python /absolute/path/shared-sim-conda/bin/python \
  --policy-python /absolute/path/pi05-conda/bin/python \
  --renderer-python /absolute/path/isaac5.1/bin/python \
  --native-library /absolute/path/libphysics_snapshot.so \
  --output /absolute/path/new-gripper-run
```

For custom models use `--profile Custom-gripper --adapter-config /absolute/path/gripper.json`,
omitting resources/checkpoint-step and keeping the remaining scene/environment arguments. Templates in
`examples/custom_policy/suites/` explicitly raise `NotImplementedError` by default, never returning placeholder actions.
state 46, tactile66, presence2, and action 78 have strict socket validation; passing interface tests does not establish model acceptance.

## Complete original GR00T gripper export

`GR00T-exported-v4-gripper-tac` accepts original native-v4 export layout: `final_model/`,
`input_meta/`, `runtime_contract/`, `EXPORT_MANIFEST.json`, and actual `result.json`.
Weights must be complete 46/78/h64/50 Hz/66-touch outputs at their actual saved step;
renaming short outputs as step 40000 or substituting Wu104 outputs does not qualify.

First use GR00T's own Conda to create a private path view of original OLD sources and check the export:

```bash
export GROOT_PYTHON="$PROJECT/envs/gr00t/bin/python"
export GROOT_SOURCE="$DOJO_EVAL_HOME/gripper-gr00t-source"
export GROOT_CHECKPOINT=/path/to/original-gr00t-gripper-export/final_model
printf '{}\n' > "$DOJO_EVAL_HOME/gripper-gr00t-bindings.json"
"$GROOT_PYTHON" -I -B portable/conda_training/specialized/native_v4/materialize.py \
  --model GR00T --suite tac --bindings "$DOJO_EVAL_HOME/gripper-gr00t-bindings.json" \
  --output "$GROOT_SOURCE"
"$GROOT_PYTHON" -I -B runtime/suites/gripper/native_gr00t.py \
  --resources "$GROOT_SOURCE" --checkpoint "$GROOT_CHECKPOINT" --step 40000 \
  --output "$DOJO_EVAL_HOME/gripper-gr00t-admission.json"
```

The source view changes only original paths by default, preserving numerical processing/algorithms. Bind missing external
model resources explicitly using unbound paths in `materialization.json` and the [native-v4 guide](../../../portable/conda_training/specialized/native_v4/README.md),
rather than Main sources. Original GR00T Python here is 3.12; host 3.11 cannot parse its sources.
CPU admission recalculates all original export SHA values, checks 115 original source files, all 1,049 BF16 tensor headers,
saved processor/four-task prompts/original normalization/46 and 78 groups, without loading tensors or starting a GPU.
The actual 40k output passed this CPU check. Nine of 10 runtime_contract sources match restored sources byte for byte;
train.py has a later resume-loader difference, whose original SHA is recorded without execution. No 10/10 match is claimed.

The full local run command follows. Add `--prepare-only` to check paths, then remove it with a **new output directory**:

```bash
python3 -I -B tools/evaluate_suite.py gripper run \
  --profile GR00T-exported-v4-gripper-tac --task R06 --checkpoint-step 40000 \
  --resources "$GROOT_SOURCE" --checkpoint "$GROOT_CHECKPOINT" \
  --scenes "$GRIPPER_SCENES" --scene-bundle "$GRIPPER_SCENE_BUNDLE" \
  --sonic "$SONIC_ROOT" --capture-config "$CAPTURE_CONFIG" \
  --sim-python "$SIM_PYTHON" --policy-python "$GROOT_PYTHON" \
  --renderer-python "$ISAAC_PYTHON" --renderer-gpu 0 --policy-gpu 0 \
  --native-library "$GRIPPER_NATIVE" --max-control-steps 10 \
  --output "$DOJO_EVAL_HOME/gripper-gr00t-r06-prepare" --prepare-only
```

The GPU indices may match if memory is sufficient; otherwise select actual separate devices.
The new worker strictly loads all 1,049 tensors, installs original gripper post-DiT head, and uses original saved processor,
full-model BF16, and get_action/decoding. State is reordered to verified original index-first training order; actions retain original DDS thumb-first.
Execution explicitly uses original collect synchronous replanning every 10 controls. This is added GR00T gripper runtime support,
not equivalence to unknown historical GR00T timing. The original 40k gripper output passed single-GPU strict loading of all 1,049 tensors and
20 original get_action calls (four actual contact observations × five modes): finite full 64×78 actions, exact repeats,
exact masked/masked-zero agreement, and actual tactile value effects in all four tasks.
See `validation/simplification/GR00T-Tac-gripper-existing40000-prediction-v1.json`.
**The new entry's full VLA→renderer→control→scoring loop has not passed acceptance**;
complete stage reports neither replace original terminal SR nor establish full Tac acceptance.

For model and renderer on different machines, explicitly use `--external-policy-socket /local/forwarded.sock`.
GR00T also needs `--native-admission /path/to/admission-copied-from-policy-machine.json`, omitting local
resources/checkpoint/policy-python. Generate a plan with `--prepare-only`, copy it to the policy machine,
start `policy_worker.py --plan /policy-machine/plan.json --socket /policy-machine/policy.sock` in its model Conda,
then establish SSH Unix socket forwarding yourself. Run with the same arguments and a fresh output.
The launcher does not automatically SSH, download weights, or start remote GPUs. The remote worker rechecks original sources/full export;
the local handshake rechecks complete strict loading and weight SHA values. A CPU receipt alone does not establish model or closed-loop acceptance.
