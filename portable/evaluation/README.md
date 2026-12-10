# Unified Randomized Policy Evaluation

Run this guide from the repository root using Python 3.10 or newer. The host launcher uses the standard library; model dependencies run in explicitly selected offline Docker containers. Isaac Sim provides policy-camera RGB rendering, MuJoCo 3.3.1 advances physics, and the policy runs in its own worker. Evaluation currently covers the 40 Main tasks (H01–H10, O01–O10, R01–R10, I01–I10), not the Dex, Tac, or physical-robot suites.

## 1. Install the evaluation runtime

Requirements: Linux x86_64, an NVIDIA RTX GPU with a compatible driver, Docker with NVIDIA Container Toolkit, `zstd`, and sufficient disk space for scenes, model weights, and images. The launcher uses one GPU; memory requirements depend on the model. XR1, pi05, and FastWAM have been exercised on an RTX 4090. Download/build steps need network access; evaluation workers run offline.

```bash
export PROJECT="$PWD"
export DOJO_EVAL_HOME="$HOME/.local/share/humanoiddojo-evaluation"
mkdir -p "$DOJO_EVAL_HOME"
command -v docker
command -v zstd
nvidia-smi

# Set HF_TOKEN_FILE to a readable token file if the scene repository is private.
# The default is the token written by `hf auth login`.
AUTH=()
HF_TOKEN_FILE="${HF_TOKEN_FILE:-$HOME/.cache/huggingface/token}"
if [ -f "$HF_TOKEN_FILE" ]; then AUTH=(--token-file "$HF_TOKEN_FILE"); fi

python3 -I -B portable/xr1_h01/fetch.py \
  --output "$DOJO_EVAL_HOME/downloads/xr1" "${AUTH[@]}" &&
python3 -I -B portable/xr1_h01/install.py \
  --archive "$DOJO_EVAL_HOME/downloads/xr1/xr1-h01-741-v1-assets.tar.gz" \
  --workspace "$DOJO_EVAL_HOME/xr1-runtime"

python3 -I -B tools/scenes.py download \
  --bundle full40-render-control \
  --output "$DOJO_EVAL_HOME/downloads/scenes" "${AUTH[@]}" &&
python3 -I -B tools/assemble_scene_bundle.py \
  --bundle full40-render-control \
  --archive "$DOJO_EVAL_HOME/downloads/scenes/full40-render-control-assets.tar.gz" \
  --output "$DOJO_EVAL_HOME/full40" &&
python3 -I -B tools/prepare_scene_bundle.py verify \
  --delivery "$DOJO_EVAL_HOME/full40"
```

Install into fresh runtime/delivery directories. The XR1 bootstrap supplies shared simulator code, GEAR-SONIC controllers, tokenizer resources, and renderer configuration; it does not restrict evaluation to XR1 or a fixed H01 start. The full40 bundle supplies the other tasks and public-to-runtime numbering.

Build the evaluation images for the selected loader (replace `XR1` with a preset below or `all`):

```bash
python3 -I -B portable/evaluation/runtime/build.py --model XR1
```

This builds the simulation image, shared XR1 policy base, and selected model image from versioned Dockerfiles. Images are built locally, not pulled from a private registry. `--dry-run` lists the build commands. These containers do not replace the Conda training workflow.

Install the host renderer using **one** of these options:

```bash
# Option A: an existing Python 3.11 interpreter.
python3.11 --version && python3.11 -m venv "$DOJO_EVAL_HOME/isaac-env"
```

```bash
# Option B: Conda installs Python 3.11 and creates the environment.
conda create --prefix "$DOJO_EVAL_HOME/isaac-env" python=3.11 pip -y
```

`venv` does not install Python itself. Continue only after the chosen environment command succeeds:

```bash
"$DOJO_EVAL_HOME/isaac-env/bin/python" --version &&
"$DOJO_EVAL_HOME/isaac-env/bin/python" -m pip install --upgrade pip &&
"$DOJO_EVAL_HOME/isaac-env/bin/python" -m pip install \
  'isaacsim[all,extscache]==5.1.0.0' --extra-index-url https://pypi.nvidia.com &&
"$DOJO_EVAL_HOME/isaac-env/bin/python" -m pip install \
  mujoco==3.3.1 numpy==1.26.0 pillow==11.3.0
```

Use the environment executable directly. The launcher preserves its path even when it is a symlink and sets `OMNI_KIT_ACCEPT_EULA=YES` when starting the renderer.

## 2. Configure, prepare, and evaluate

Configure once after installing the resources:

```bash
python3 -I -B evaluate.py configure \
  --reference-runtime "$DOJO_EVAL_HOME/xr1-runtime" \
  --scene-bundle "$DOJO_EVAL_HOME/full40" \
  --workspace "$PROJECT/runs/evaluation" \
  --isaac-python "$DOJO_EVAL_HOME/isaac-env/bin/python" --gpu 0
python3 -I -B evaluate.py tasks
python3 -I -B evaluate.py prepare --tasks H01
python3 -I -B evaluate.py run --model XR1 --task H01 --preflight-only
```

Machine-specific settings are saved to `runs/evaluation-config.json`, excluded from the release inventory. `--config /absolute/path/local.json` or `HUMANOIDDOJO_EVAL_CONFIG` selects another file. The evaluation output workspace must be disjoint from the installed runtime and full40 delivery. `prepare` extracts and verifies selected task assets; it does not run or download a policy. `--preflight-only` checks randomization and physics stabilization; it does not start the renderer or load policy weights. Full inference verifies the rendering path.

Provide your trained XR1-compatible checkpoint:

```text
models/xr1-h01/
  data_features.json
  pretrained_model/config.json
  pretrained_model/model.safetensors
```

Then run with a generated configuration and an arbitrary model name:

```bash
python3 -I -B evaluate.py init-adapter --from-model XR1 \
  --name MyTrainedPolicy --output "$DOJO_EVAL_HOME/my-model"
export CHECKPOINT="$PROJECT/models/xr1-h01"
python3 -I -B evaluate.py run \
  --model-config "$DOJO_EVAL_HOME/my-model/model.json" \
  --checkpoint "$CHECKPOINT" --task H01 --episodes 1
python3 -I -B evaluate.py summarize
```

The checkpoint is an external prerequisite, not a generated dummy or a download bundled with the launcher. Reusing a preset requires its native checkpoint format. Existing adapter directories are never overwritten by `init-adapter`; select a fresh directory when creating another configuration.

Use `--tasks H01 R01` to select multiple tasks, `--episodes 5` for five independent new starts per task, and `--max-seconds 180` for the simulated scoring horizon. Prepare every selected task first. A shorter horizon is diagnostic and is grouped separately in summaries. `--dry-run` validates the model/checkpoint/image selection without launching workers; it is not a substitute for preflight or a real run.

Every episode freshly samples robot/object positions and headings **within the task's allowed randomization rules**. Fixed fixtures remain fixed. The native validity checks and standing stabilization run before scoring. The generated state is saved once and reused for that episode's preflight and execution. There is no public fixed-start `--trial` argument. Random seeds, resulting state hashes, checkpoint hashes, runtime image IDs, and scoring-rule hashes are recorded for diagnosis and comparison. Fresh samples do not necessarily equal the paper's fixed evaluation bank, so local results are labeled non-formal.

## 3. Connect your own model

A model name is not an architecture detector. For an existing architecture, use `init-adapter --from-model XR1` (or another preset) to copy its loader contract and give it any display name. For a new architecture:

```bash
python3 -I -B evaluate.py init-adapter \
  --name MyNewArchitecture --output "$DOJO_EVAL_HOME/custom-model"
```

Implement the generated `new_model.py` and set the Docker `image`, `factory`, state ordering, action rate, horizon, and parameters in `model.json`. The template deliberately raises `NotImplementedError` until a real loader and predictor are supplied. Build your dependency image locally, then launch with `--model-config "$DOJO_EVAL_HOME/custom-model/model.json" --checkpoint ... --task R01`. No `--model` or registry edit is needed.

The factory `create_policy(config)` receives `checkpoint` (`/checkpoint`, read-only), `parameters`, and `model`. It returns an object with:

- `reset(episode)`: receives `episode["instruction"]`; clears episode history.
- `predict(observation)`: receives `rgb` (`uint8 [480,640,3]`), physical `state` in the configured joint order, and a per-call integer `seed`.
- `close()`: releases model resources.

Return finite physical `float32 [action_horizon,78]` actions. Columns `0:64` are GEAR-SONIC motion tokens; `64:71` and `71:78` are left/right Dex3 joint targets in **thumb_0, thumb_1, thumb_2, index_0, index_1, middle_0, middle_1** order. Normalization, native action conversion, and model loading belong inside the adapter. An arbitrary joint-action policy needs an explicit conversion to this controller contract. Omit `checkpoint_format` for a new architecture so the adapter owns its checkpoint validation; display names and checkpoint layout checks are independent.

The adapter directory is mounted at `/plugin`, weights at `/checkpoint`, and repeated `--resource NAME=/absolute/path` bindings at `/resources/NAME`, all read-only. Workers use no network. Include tokenizer/base-model/VAE files locally when your architecture requires them.

## 4. Built-in adapters and resources

| Preset | Required additional resource bindings | Native action timing |
|---|---|---|
| XR1 | Shared runtime tokenizer | 50 Hz, horizon 30 |
| pi05 | Shared runtime tokenizer; checkpoint-bound Orbax parameters and normalization assets | 50 Hz, horizon 16 |
| Psi0 | `qwen`, `clip` | 30 Hz, horizon 30 |
| GR00T | `cosmos` | 50 Hz, horizon 40 |
| XiaomiXR1 | `qwen` | 30 Hz, horizon 30 |
| FastWAM | `wan`, `text_cache` | 10 Hz, horizon 32, linearly resampled to 50 Hz/horizon 160 |

Resource values are local absolute paths. See `models.json` and `checkpoint_layout.py` for required native checkpoint files. Auxiliary models and normalization statistics must correspond to the trained checkpoint; the launcher does not download them automatically. For example, after building FastWAM's image and obtaining compatible weights, Wan VAE files, and task-specific T5 embeddings:

```bash
python3 -I -B portable/evaluation/runtime/build.py --model FastWAM
python3 -I -B evaluate.py prepare --tasks R01
python3 -I -B evaluate.py run --model FastWAM \
  --checkpoint "$PROJECT/models/fastwam-r01-r10" --task R01 \
  --resource "wan=$PROJECT/models/fastwam-resources/wan22" \
  --resource "text_cache=$PROJECT/models/fastwam-resources/text-cache-r01-r10"
```

Low-level control runs at 50 Hz and MuJoCo physics at 500 Hz. Model-native action rates are separate; 30 Hz adapters are resampled by the runtime. Replanning occurs every ten control ticks. The runtime supplies task camera profiles; each adapter applies its own preprocessing and action conversion.

FastWAM observation fingers are index-first, but its `teleop.*_hand_joints` predictions are already thumb-first. The adapter explicitly keeps these orders separate; applying the observation permutation to output actions was incorrect. Regression tests cover asymmetric finger commands and native interpolation. Correct wiring does not guarantee successful task completion.

## 5. Results and validation

Each episode creates `<workspace>/runs/<timestamp>-<task>-random/` containing `result.json`, `provenance.json`, `request.json`, `initial-state/`, worker logs, and (for full inference) `simulation/outcome.json` plus recorded trajectory and policy requests. `latest-summary.json` aggregates the latest invocation. `summarize` groups comparable random-start runs by model, checkpoint, configuration, scoring rules, and horizon. Infrastructure `ERROR`, diagnostic preflight, and scored task `SUCCESS`/`FAILURE` remain distinct.

Prior local validation loaded real XR1, pi05, and FastWAM weights; Psi0, GR00T, and XiaomiXR1 had module-import checks, not full closed-loop task acceptance. In an R01 same-start diagnostic, correcting FastWAM's output hand order removed the action permutation error, but the episode still failed the barcode-scanning condition. This is not evidence that all six policies pass R01 or that all newly built images have completed GPU rollouts. See [validation](VALIDATION.md) for the publication checkout checks.

Run the portable CPU contracts (NumPy required; no weights, scenes, or GPU):

```bash
"$DOJO_EVAL_HOME/isaac-env/bin/python" -m venv "$DOJO_EVAL_HOME/test-env"
"$DOJO_EVAL_HOME/test-env/bin/python" -m pip install numpy==1.26.4
"$DOJO_EVAL_HOME/test-env/bin/python" -I -B -m unittest discover \
  -s portable/evaluation/tests -v
```
