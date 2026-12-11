# Dex / Tac interfaces for your own model

Copy the matching JSON and `adapter.py` into your own directory. Specify the actual checkpoint directory and every loaded
weight/configuration file, then implement loading, reset, and prediction using your model's original logic. The template raises NotImplementedError
and never generates placeholder actions. Checkpoint files have SHA records, which do not prove your loader strictly loaded every parameter.

The two contracts are not interchangeable:

| Template | Observation | Physical action | Touch |
|---|---|---|---|
| `fivefinger.json` | state 72 | SONIC64 + left20 + right20 = 104 | `[2,1,24,32]` |
| `gripper.json` | state 46 | SONIC64 + left7 + right7 = 78 | left33 + right33, lossless view `[2,1,3,11]` |

RGB must be actual policy-camera 480×640×3 uint8; state, actions, and touch must be finite FP32.
presence is bool[2], indicating sensor availability per hand; zero contact is not missing data. Gripper touch is already
normalized by the original 0.015 m scale; do not scale again or interpolate into a five-finger TacMap. JSON specifies state order;
convert using saved training joint_names rather than guessing from dimensions. Return full physical actions rather than
29 body joint angles or truncated 104-dimensional output. Five-finger uses an explicit new queue-hold/50 Hz schedule, holding
the last row while waiting for the next chunk. Gripper uses original collect synchronous replanning every 10 control ticks,
preserving the full native action timebase. A custom protocol does not reproduce an original method's formal SR by itself.

For five-finger Dex without touch, set suite=dex and tactile=false. The scene still captures and validates the complete
TacMap, while the adapter receives tactile=None. Five-finger Tac uses suite=tac/tactile=true.

Start a standalone policy service with **your model's Conda Python**:

```bash
"$POLICY_PYTHON" -I -B runtime/suites/custom_policy.py \
  --config /absolute/path/to/my-model/fivefinger.json --suite tac --task S04 \
  --socket /absolute/path/to/new-private-directory/policy.sock
```

To use the same original five-finger scenes and scoring entry, take the full run command in `runtime/suites/dex_tac/README.md`
and select `--profile Custom-wuji --adapter-config /absolute/path/fivefinger.json
--execution custom-queue-hold-50hz`. Omit original-method resources/checkpoint arguments; retain model Conda
Python, scene, renderer, SONIC, and scoring native-library arguments. The launcher starts the policy service.
For a separate service, supply `--external-policy-socket` and omit policy-python.

Gripper uses the separate `python tools/evaluate_suite.py gripper run --profile Custom-gripper
--adapter-config /absolute/path/gripper.json` entry. See the remaining arguments in
`runtime/suites/gripper/README.md`; the Wu entry is not for gripper. Policy interface tests cover CPU processes and
array contracts. The new gripper entry has actual CPU control/scoring and single-frame RTX evidence, but no accepted neural closed loop/SR.

## Start your model from a template

Follow the [five-finger installation steps](../../../runtime/suites/dex_tac/README.md) or
[gripper installation steps](../../../runtime/suites/gripper/README.md) to prepare environments, scenes, and native scoring libraries.
Each entry uses its own original simulation version. Select one template and copy it outside the repository:

```bash
export PROJECT="$PWD"
export MY_POLICY=/path/to/model-adapter-outside-repository
export POLICY_PYTHON=/path/to/model-conda/bin/python
mkdir -p "$MY_POLICY"
cp examples/custom_policy/suites/adapter.py "$MY_POLICY/adapter.py"
# Select fivefinger.json or gripper.json; do not overwrite the same model.json with both.
cp examples/custom_policy/suites/fivefinger.json "$MY_POLICY/model.json"
```

Edit the copied `model.json`: set actual absolute checkpoint paths, all loaded weight/configuration files,
the model's actual horizon, policy_hz, and known training steps. For sharded weights, list the index and every loaded shard.
Implement actual model loading, `reset(seed,task)`, and `predict(...)` in `adapter.py`.
`task` is a public task ID; select the corresponding prompt/task encoding used by your training.
The adapter preserves original normalization, state order, sampling precision, and action denormalization.
Do not run an unimplemented template; it explicitly refuses execution.

The complete five-finger command is below. Set `SCENES/RENDER_BUNDLE/SONIC_ROOT/WUJI_NATIVE`
to verified actual resources from the five-finger guide and use your model's Conda environment.

```bash
export WUJI_NATIVE="$PROJECT/runs/my-wuji-native/libphysics_snapshot.so"
python3 -I -B tools/evaluate_suite.py run \
  --profile Custom-wuji --suite tac --task S04 \
  --adapter-config "$MY_POLICY/model.json" --execution custom-queue-hold-50hz \
  --initial-state-version fixed-delivery \
  --scenes "$SCENES" --render-bundle "$RENDER_BUNDLE" --sonic "$SONIC_ROOT" \
  --sim-python "$PROJECT/envs/eval-wuji/bin/python" --policy-python "$POLICY_PYTHON" \
  --renderer-python "$PROJECT/envs/eval-isaac/bin/python" \
  --renderer-runtime "$PROJECT/portable/xr1_h01/runtime-template/runtime/xr1-741/active" \
  --native-library "$WUJI_NATIVE" --max-control-steps 10 \
  --output /path/to/new-fivefinger-custom-model-run
```

For Dex models, set `suite=dex,tactile=false` in the copied configuration and `--suite dex` in the command.
Fixed initialization uses the original `fixed-delivery` bank. Explicit selection of a new English bank needs separate records and statistics.

For gripper, first copy `gripper.json` and implement the actual model, then use variables defined in the gripper guide:

```bash
python3 -I -B tools/evaluate_suite.py gripper run \
  --profile Custom-gripper --task R06 --adapter-config "$MY_POLICY/model.json" \
  --scenes "$GRIPPER_SCENES" --scene-bundle "$GRIPPER_SCENE_BUNDLE" \
  --sonic "$SONIC_ROOT" --capture-config "$CAPTURE_CONFIG" \
  --sim-python "$SIM_PYTHON" --policy-python "$POLICY_PYTHON" \
  --renderer-python "$ISAAC_PYTHON" --native-library "$GRIPPER_NATIVE" \
  --max-control-steps 10 --output /path/to/new-gripper-custom-model-run
```

First add `--prepare-only` to check paths and CPU configuration, then select a new output for actual execution.
Ten control steps only check closed-loop integration; formal time limits and complete task acceptance are separate.
Results include actual actions/physics trajectories, touch, and replayable stage evidence. This interface neither generates nor replaces historical terminal SR.
CPU template/socket tests, actual model inference, and complete task scores are recorded separately.
