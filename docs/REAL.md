# Real: original repository contents and scope

The agreed scope covers deployment software startup, collection software startup, offline data checks, and training; task scoring is not required. This round starts with software and offline acceptance without connecting a physical robot. Record software startup, offline contracts, and training separately; none substitutes for another.

The `main` branch of `git@github.com:HumanoidDojo/HumanoidDojo-Benchmark.git` was retrieved over SSH at commit `bbe7659c36217ceb8dddc7bd1b8e72df3f73090c`, matching the baseline before these changes. All 102 Real-related paths were checked byte for byte against the remote. Local adaptations were not overwritten and nothing was pushed upstream.

The [source synchronization record](../validation/simplification/real-source-sync.json) lists each path and source SHA256.

## Original entry points

- [Psi0 physical-robot module](../benchmark/sources/models/Psi0/real/README.md): original Conda environment, image service, and deployment entry point.
- [SONIC + Dex1 deployment](../benchmark/sources/models/Psi0/real/SONIC/DEPLOYMENT.md): original four-process camera, policy service, C++ controller, and RTC client workflow.
- [Original physical-robot training recipe](../benchmark/recipes/realrobot_v3_maching_20261202.json): four-task 30 Hz data and original Psi0/GR00T settings.
- [Original physical-robot Conda definition](../benchmark/sources/models/Psi0/real/psi_deploy_env.yaml). The physical controller still requires the Unitree SDK, GR00T-WholeBodyControl, and other dependencies specified by the original workflow.

List the logical tasks and available 30 Hz data with `python tools/tasks.py --suite real`:

1. `drawer_pick_toy`
2. `kneel_pick_toy_to_basket`
3. `place_cushion_on_chair`
4. `throw_trash_long_dis`

## What the Git repository does not establish

The four task names are mainly registered in training recipes and data inventories. General deployment code and collection accept/discard operations do not establish complete benchmark time limits, initial conditions, success criteria, or physical trial acceptance records for these tasks.

A second Git SSH check of main returned the same commit. The four task names only appeared in training recipes, data inventories, and file disposition lists, not task-specific criterion implementations. `validation/methods-real-download.json` and `rc5-real-download.json` record verified Main H01 downloads; “real” in those filenames does not mean physical-robot acceptance.

The six methods' Real entries are therefore included in software and training acceptance, with `scoring=false` and `live_hardware=false`; no new success criterion or scorer is added. Original deployment, collection, and training sources remain. Update software and offline results after execution rather than marking them passed in advance. See the [acceptance policy](../resources/acceptance-policy.json) and [Real scope record](../validation/simplification/real-acceptance-scope.json).


## Reproducible software and offline checks (Conda)

Run from the repository root. First create a separate CPU environment for collection imports and offline checks. This is not a policy training environment or a physical-controller performance test. Use a prefix without spaces to avoid native compilers splitting paths.

```bash
export PROJECT="$PWD"
export REAL_SW_ENV="$HOME/.local/share/humanoiddojo/envs/real-software"
conda create -y --prefix "$REAL_SW_ENV" python=3.10.20 pip
"$REAL_SW_ENV/bin/python" -m pip install \
  -r "$PROJECT/environments/conda/real-software/requirements.txt"
"$REAL_SW_ENV/bin/python" -m pip check
```

The dependency lock includes original LeRobot Git `a445d9c9...`, datasets 3.6.0, NumPy 1.26.4, and CPU PyTorch 2.6.0. These checks cover Python imports and data interfaces; a CPU Torch build does not establish a GPU policy training environment. Each method still uses its own training environment.

Prepare a private copy of the original Psi0 software and original calibration:

```bash
python3 -I -B portable/real/prepare.py --output "$PROJECT/runs/real-software"
export REAL_PSI_ROOT="$PROJECT/runs/real-software/Psi0"
export REAL_SONIC_SOURCE="$PROJECT/runtime/suites/real/GR00T-WholeBodyControl"
python3 -I -B portable/real/check_software.py \
  --prepared-root "$REAL_PSI_ROOT" --python "$REAL_SW_ENV/bin/python" \
  --sonic-source "$REAL_SONIC_SOURCE" \
  --output "$PROJECT/runs/real-software-check"
```

`passed: true` means the original collection launcher/exporter CLI imports, argument parsing, and RealSense module import succeeded. Checks use original `--help` or non-`__main__` imports without starting collection tmux, camera pipelines, DDS, or a C++ controller. Depth in the original camera protocol is a zero placeholder buffer, not measured depth.

Minimal Python dependencies were restored from pinned Git blobs into [runtime/suites/real](../runtime/suites/real/README.md); source paths on another machine are no longer required. Prepare the original C++ controller, model/robot configuration, SDK, and hardware following the original deployment guide. For full external sources, `prepare.py --sonic-source ... --simple-source ...` explicitly replaces aliases. Private copies do not modify source directories or data.

The original deployment client also has a safe check mode, requiring a deployment Conda environment with the original Unitree SDK installed. Set `PSI_DEPLOY_PYTHON` to your actual environment:

```bash
export PSI_DEPLOY_PYTHON=/path/to/deployment-conda/bin/python
"$PSI_DEPLOY_PYTHON" -I -B "$REAL_PSI_ROOT/real/SONIC/run_psi0_rtc_sonic_dex1.py" \
  --official-client "$REAL_SONIC_SOURCE/psi_rtc_sonic_client.py" \
  --instruction 'software acceptance only' --check
```

Expected output is `OFFICIAL CLIENT READY` and `DEX1 LIVE CONTROL: disabled`. This mode exits before constructing the physical controller. Live flags were not enabled and no connected-hardware acceptance was performed in this round.

Check the existing four-task data:

```bash
"$REAL_SW_ENV/bin/python" -I -B portable/real/check_data.py \
  --dataset-root /path/to/Dataset.v4/Humanoid-Real/maching \
  --output "$PROJECT/runs/real-data-check"
```

See [Real offline data](../portable/real/README.md) for arguments and original converter comparisons, and [offline acceptance evidence](../validation/simplification/real-fourtask-offline-data.json) for official inventory verification. A structural CLI pass does not authenticate custom data against the official file identities. The tool checks all numeric values and complete videos, preserving existing 30 Hz data without new splits or resampling.

## Software loading of the original Psi0 model service

With original-format Real training output, load the service on localhost and query health:

```bash
python3 -I -B portable/real/check_policy_server.py \
  --source "$REAL_PSI_ROOT" \
  --run-dir /path/to/original-real-training-output \
  --python "$PROJECT/envs/psi0/bin/python" \
  --qwen /path/to/matching-local-qwen-config-and-processor \
  --gpu 0 --step 40000 --output "$PROJECT/runs/real-policy-check"
```

The GPU must be idle. The tool copies run configuration into a private directory, reads the original checkpoint, and explicitly binds local Qwen resources as the Main Psi0 adapter does, preserving model and weight bytes. It binds only to `127.0.0.1`, queries `/health` and `/info`, then stops. It sends no WebSocket observations, generates no control actions, and connects to no physical robot. This Psi0 loader does not apply directly to other methods.

## Completed and pending checks

- CPU checks covered all four tasks, 200 episodes, 187,929 frames, and all 200 videos. All 424 files matched the frozen inventory; all 1,009 outputs of the original/new native-v4 converters matched.
- All six original Psi0 offline virtual-hand conversion tests passed before and after, using the restored original 904-byte calibration without recalibration.
- Original collection launcher/exporter CLI and camera imports, and the original deployment client's `--check`, passed before and after.
- The existing original Psi0 40k Real model service loaded and returned `/health` and `/info` before and after, without control inference or hardware connection.
- `BeijingXR1` in original native-v4 is Beijing Open-X-Humanoid XR1. Its original Real46 training entry is restored. All 815 BF16 tensors of the existing 40k model reloaded strictly; four actual task observations produced finite full 30×78 physical actions, identical on repeated inputs. This software load/inference check used zero optimizer updates; it is not fresh training or a physical deployment comparison.
- These checks do not replace retraining, weight reload, or deployment adaptation for each method. Incomplete entries remain pending in the acceptance matrix.

## Original Real training branches

Each of the six methods uses its own training environment. Preserve the original data version and joint order before selecting an entry:

| Method | Entry | Original data / contract |
|---|---|---|
| XR1 | `--specialized native-v4 --suite Real` | Original Beijing XR1 Real46, 200 episodes, 30 Hz, state 46/action 78/h30 |
| Psi0 | `--specialized real-psi0 --suite Real` | Original Real160, 30 Hz, state 43/action 78 mapped to 45/80, h30 |
| GR00T | `--specialized native-v4 --suite Real` | Original Real160 / saved processor, h40 |
| FastWAM / π0.5 / XiaomiXR1 | `--specialized native-v4 --suite Real` | Original Real200, 30 Hz, each model's original view and native save format |

Original XR1 example, reusing the pinned weights and tokenizer resources named in the root README:

```bash
python3 tools/setup_training_runtime.py
python tools/train.py XR1 --specialized native-v4 --suite Real \
  --legacy-root "$PROJECT" --env-prefix "$PROJECT/envs/xr1" \
  --prepared-data /path/to/original-real200-prepared-view/real_30hz \
  --resource runtime="$PROJECT/envs/native-video" \
  --resource weights="$PROJECT/models/xr1/stage2" \
  --resource tokenizer="$PROJECT/models/xr1/tokenizer" \
  --data-verification structure --check-env \
  --output "$PROJECT/runs/xr1-real46-check"
```

First [prepare a view with the original converter](../portable/conda_training/specialized/native_v4/README.md#prepare-views-from-existing-official-raw-data)
from existing raw data; a prepared directory from the old server is not required. Remove `--check-env`,
choose a fresh output, and add the original `--gpus 0,1,2,3,4,5,6,7` to train with the default 40,000-step schedule.
See the [original Real160 entry](../portable/conda_training/specialized/real_psi0/README.md) for Psi0's separate data and commands.
Record saver checks, existing-model reload, and retraining acceptance separately.

An explicit `--specialized real-xr1` 43-dimensional recipe is also available for extension research. Its four-task loss/action/
gradient checks used zero updates and do not replace the original Real46 workflow. The earlier claim of an incomplete XR1 Real baseline
was based only on the old 160-episode scaffold and is corrected by the [original Real46 identity audit](../validation/simplification/Real-XR1-original-native46-baseline-identity.json).
The two recipes do not claim behavioral equivalence.
