# Unified policy evaluation with Conda

The default backend starts three separate native processes: a policy in that model's Conda environment, MuJoCo/SONIC simulation in a small Conda environment, and Isaac Sim rendering in its own Python 3.11 environment. No Docker executable is required for this backend. Each policy reuses its independent `envs/<model>` training environment; the launcher never imports its ML libraries into the host or simulator.

This entry implements **Main's 40 tasks only**. `--suite Dex`, `Tac`, or `Real` fails explicitly because those suites require their own observation/action and scoring contracts. Existing five-finger assets and native real-robot sources are not equivalent to an integrated accepted evaluator. Their remaining work is tracked in [the acceptance matrix](../../resources/acceptance-matrix.json). This entry does not change Main's physics, SONIC implementation, normalization, camera settings, native action resampling, random initialization or outcome rules.

Main/Dex/Tac require training, closed-loop and scoring acceptance. Real requires deployment/collection software startup, offline data checks and training only; neither Real scoring nor a live robot connection is required in this round.

## 1. Install the evaluation runtime

Use Linux x86_64, Conda, an NVIDIA RTX GPU with a compatible driver and Vulkan/EGL support, `libGL`/`libEGL`, FFmpeg, and `zstd`. Driver and system-library installation remain host-specific. There is no need to install all model environments. Large installer temporary files and pip caches default to the ignored `PROJECT/runs/.cache/evaluation-install/` directory; explicit `TMPDIR` and `PIP_CACHE_DIR` overrides are respected.

Run from the repository root:

```bash
export PROJECT="$PWD"
export DOJO_EVAL_HOME="$HOME/.local/share/humanoiddojo-evaluation"

# Inspect commands without installing packages.
python tools/setup_evaluation.py sim --dry-run
python tools/setup_evaluation.py isaac --dry-run

# Install the two shared evaluation workers.
python tools/setup_evaluation.py sim \
  --sim-runtime /absolute/path/humanoiddojo-sim-cp311-linux-x86_64-v1.zip
python tools/setup_evaluation.py isaac

# Install one model environment, or reuse an already installed training prefix.
python tools/setup_training.py XR1
# Equivalent model-environment entry (reuses an existing training prefix):
python tools/setup_evaluation.py XR1
```

The six model names are `XR1`, `Psi0`, `pi05`, `GR00T`, `FastWAM`, and `XiaomiXR1`. The verified native `sim` profile requires CPython **3.11.18** and the [hash-locked runtime artifact](../../environments/conda/sim/README.md). Its original ONNX Runtime **1.32.0 / fab30a4** is a private cp311 build unavailable from public PyPI. The project-derived wheels preserve the original installed code, native libraries and licenses; they are explicitly not upstream official wheels. Installation fails before creating an environment if the pinned artifact is missing or differs. It never substitutes another ONNX Runtime build. The legacy Docker requirements remain a separate historical profile. `isaac` pins Isaac Sim **5.1.0.0** and its renderer dependencies. These environments do not contain pretrained weights or scene assets. A successful installation is not GPU or checkpoint acceptance.

The existing resource installation remains unchanged:

```bash
mkdir -p "$DOJO_EVAL_HOME"
# For a private/gated resource, append --token-file /absolute/private/hf-token.
python3 -I -B portable/xr1_h01/fetch.py \
  --output "$DOJO_EVAL_HOME/downloads/xr1"
python3 -I -B portable/xr1_h01/install.py \
  --archive "$DOJO_EVAL_HOME/downloads/xr1/xr1-h01-741-v1-assets.tar.gz" \
  --workspace "$DOJO_EVAL_HOME/xr1-runtime"
python3 -I -B tools/scenes.py download \
  --bundle full40-render-control --output "$DOJO_EVAL_HOME/downloads/scenes"
python3 -I -B tools/assemble_scene_bundle.py \
  --bundle full40-render-control \
  --archive "$DOJO_EVAL_HOME/downloads/scenes/full40-render-control-assets.tar.gz" \
  --output "$DOJO_EVAL_HOME/full40"
python3 -I -B tools/prepare_scene_bundle.py verify \
  --delivery "$DOJO_EVAL_HOME/full40"
```

The historical XR1 resource bootstrap supplies shared controller/renderer code and resources for all six policies. It does not restrict the task selection to H01 or select a saved starting state.

## 2. Configure, prepare and evaluate

```bash
python3 -I -B evaluate.py configure \
  --reference-runtime "$DOJO_EVAL_HOME/xr1-runtime" \
  --scene-bundle "$DOJO_EVAL_HOME/full40" \
  --workspace "$PROJECT/runs/evaluation" \
  --sim-python "$PROJECT/envs/eval-sim/bin/python" \
  --isaac-python "$PROJECT/envs/eval-isaac/bin/python" --gpu 0
python3 -I -B evaluate.py tasks
python3 -I -B evaluate.py prepare --tasks H01
python3 -I -B evaluate.py run --model XR1 --task H01 --preflight-only
```

Configuration defaults to `runs/evaluation-config.json`; use `--config` or `HUMANOIDDOJO_EVAL_CONFIG` to select another file. Interpreter paths are preserved, including virtual-environment symlinks. Use `--policy-python /absolute/env/bin/python` on `configure` or `run` to override the policy interpreter. A model JSON can also declare `policy_python`. Otherwise each built-in selects `envs/<model>/bin/python` automatically.

For a checkpoint compatible with its native adapter:

```bash
python3 -I -B evaluate.py run --model XR1 \
  --checkpoint "$PROJECT/models/xr1-h01" --task H01 --episodes 1
python3 -I -B evaluate.py summarize
```

Export a completed native training output before evaluation:

```bash
python3 -I -B evaluate.py export --model XR1 \
  --checkpoint "$PROJECT/runs/my-xr1-training" \
  --output "$PROJECT/runs/my-xr1-evaluation-export"
python3 -I -B evaluate.py run \
  --model-config "$PROJECT/runs/my-xr1-evaluation-export/model.json" \
  --checkpoint "$PROJECT/runs/my-xr1-evaluation-export/checkpoint" --task H01
```

The exporter uses that model's Python. It binds the saved native weights, model configuration and actual training statistics, records their hashes, and sets `evaluation_reload_validated=false` because packaging alone does not test reload. Separate acceptance reports record measured reload results. No statistics are recomputed. XR1 takes normalization from the saved run metadata when its native checkpoint only records the dataset path. Psi0 binds its run configuration and prepared training statistics. pi05 preserves its native Orbax assets, saved action horizon and `paligemma_tokenizer.model`. GR00T retains the processor/statistics files. FastWAM selects the declared training timebase: the original stride5/horizon160 branch remains unchanged, while the actual stride1 trainer exports horizon32. Xiaomi's ordinary Lightning or full ZeRO2 model state is re-enveloped without changing tensor values or dtypes; incomplete/partitioned weights are rejected. Its exported action clock comes from the actual training manifest (50 Hz for the current Conda recipe); the historical built-in 30 Hz preset remains unchanged.

`--checkpoint` can also resolve a raw training manifest when its artifact already satisfies the adapter layout. Missing export metadata still produces a layout error; use `export` to prepare the supported package. Neither a manifest nor a successful packaging check proves real-weight inference.

Use `--tasks H01 R01` for multiple tasks and `--episodes 5` for fresh starts. `--max-seconds 180` retains the native scoring horizon; shorter horizons are diagnostics and grouped separately. `--dry-run` checks configuration, selected interpreters and checkpoint layout without launching simulation or loading the model. Preflight tests reset/controller initialization only; it does not launch the policy or renderer.

### Main scoring

The default Main protocol is `phase-completion-v1-20261203`. Each episode still uses a fresh valid random start shared by preflight and execution. Local runs keep `formal_baseline=false`. Scoring the same evidence does not guarantee identical observations or trajectories on a new rollout.

The online monitor determines when simulation stops. Its verdict is stored in `online_status` and `simulation/outcome.json`. The leaderboard observer samples the scored start, the 12 Hz grid on the 500 Hz physics clock and the final step. It preserves irreversible failures and checks retained phase conditions at the last observation. A valid run succeeds when all required phases, terminal conditions and constraints pass with no terminating failure. An online review can therefore receive a definitive leaderboard score. Execution errors, invalid runs and missing evidence cannot produce successes.

New runs use observer revision `main-grid-v2`. All 40 tasks use the pinned December 3 physical predicates, including the three industrial part tasks. The online collector keeps its own stop rules. Phase and terminal timers snap to a 2 ms tick only within 1 ns of that tick. The last observation bypasses sampling throttling while retaining the elapsed time since the previous sample. The ordinary pass still measures the archived 12 Hz grid, including for drawer and cushion stability.

When the final goal passes but required process phases are missing (`record_review`), the simulation worker replays recorded actuator controls on a private copy of the initial scored state. It checks the physics and contact digest across every step, captures at 500 Hz and observes at 20 Hz plus the last step. Only a matching reconstruction can resolve the conflict. A verified complete record with an unmet process phase is a failure with its earned points. Missing evidence stays unresolved. Review evidence accompanies the primary observations and the CLI recomputes the verdict from both. The extra pass runs only for conflicts and may extend wall time. No policy calls or camera renders are repeated.

| Field | Definition |
| --- | --- |
| `status` | Leaderboard verdict for a completed episode. See `simulation/stage-score.json` for the runtime snapshot and source hashes. |
| `sr` | Percentage of judged episodes scored as successes, null when none are judged. The separate `success_rate_all_requested` and `success_rate_valid` fields are fractions. |
| `ps` | Mean of known scores, including failed episodes. A completed phase earns its entire budget. An incomplete phase earns zero. Unknown evidence remains unscored. Quality metrics and recoverable events add no points or deductions. |
| `stage_rates` | Completion percentages by phase within a task. `stage_counts` lists the denominators. Each phase is counted separately. |

For example, public H10 uses phase weights 1, 2, 2 and 2 out of 7. Completing only phases 2 and 3 earns 4/7 of 100 points. The score uses full precision before display rounding.

Use `evaluate.py summarize` to group results by task, initialization, scoring protocol, observer revision and model configuration. Existing terminal-only results retain their recorded verdicts. Each new run writes `stage-events.jsonl` and a versioned `observations.jsonl` under `simulation/`. Use a new output directory when replaying that evidence.

```bash
python3 -I -B tools/score.py --suite main --input "$RUN/simulation" --output "$RUN/replayed-main-score"
```

The offline scorer uses the same final phase checks for these versioned observations. Older observation files keep their recorded semantics. A missing physical interval cannot be recovered from those events alone. The 50 Hz state trace alone does not capture all contacts on the scoring grid.

## 3. Connect your own model

Reuse a built-in architecture with an unrestricted display name:

```bash
python3 -I -B evaluate.py init-adapter --from-model XR1 \
  --name MyTrainedPolicy --output "$DOJO_EVAL_HOME/my-model"
python3 -I -B evaluate.py run \
  --model-config "$DOJO_EVAL_HOME/my-model/model.json" \
  --policy-python "$PROJECT/envs/xr1/bin/python" \
  --checkpoint "$PROJECT/models/xr1-h01" --task H01
```

For a new architecture, omit `--from-model`. Implement the generated `new_model.py` and select its Conda interpreter. The template raises `NotImplementedError` until a loader and predictor exist. No registry edit is required. Omit `checkpoint_format` for a custom checkpoint layout; a display name does not select a checkpoint architecture.

The factory receives `checkpoint`, `parameters`, `model`, and an explicit `runtime_paths` mapping. Implement `reset(episode)`, `predict(observation)`, and `close()`. Main's inputs are `uint8 RGB [480,640,3]`, a finite physical state vector in the configured joint order (43 joints, optionally three gravity values), and a per-call random seed. Return finite physical `float32 [action_horizon,78]`: SONIC64, then left and right Dex3 targets7. Hand order is `thumb_0, thumb_1, thumb_2, index_0, index_1, middle_0, middle_1`. Normalization and native action conversion belong inside the adapter. This Main contract does not describe Wuji or real-robot interfaces.

All weights and auxiliary resources must already be local. Supply each required resource with `--resource NAME=/absolute/path`:

| Model | Auxiliary resource names |
|---|---|
| XR1 | Tokenizer from the verified shared runtime |
| pi05 | Tokenizer from the verified shared runtime |
| Psi0 | `qwen`, `clip` |
| GR00T | `cosmos` |
| XiaomiXR1 | `qwen` |
| FastWAM | `wan` (contains `Wan2.2_VAE.pth`), `text_cache` (task-specific T5 embeddings) |

Adapters retain their native checkpoint contracts in `checkpoint_layout.py` and model-specific state/action ordering in `models.json`. Matching resources are required for the selected checkpoint. The native policy process receives offline model-library flags, but a Conda environment is not a container sandbox and does not enforce network or filesystem isolation.

## 4. Reference backend and validation

Existing local configurations without a `backend` field retain their historical Docker workflow. To select it explicitly for comparison, build the existing images and configure a separate file:

```bash
python3 -I -B portable/evaluation/runtime/build.py --model XR1
python3 -I -B evaluate.py configure --backend docker \
  --config "$PROJECT/runs/evaluation-docker.json" \
  --reference-runtime "$DOJO_EVAL_HOME/xr1-runtime" \
  --scene-bundle "$DOJO_EVAL_HOME/full40" \
  --workspace "$PROJECT/runs/evaluation-docker" \
  --isaac-python "$PROJECT/envs/eval-isaac/bin/python"
```

Legacy Docker custom adapters additionally require an `image` field. Native configurations do not. For a driver that needs an existing CUDA compatibility library, use `--cuda-compat-lib /absolute/library/directory` (it must contain `libcuda.so.1`) or save it in the model configuration. Exports inherit an explicit `cuda_compat_lib` from the saved training configuration. The selected prefix libraries and this declared compatibility path apply only to that policy process; no JAX/Torch versions or compiler optimizations are changed. The runtime records selected interpreter versions, installed-package metadata, source hashes, checkpoint hashes, initial-state hashes and rule hashes. Workers run in separate process groups and are stopped together, including on failure or interruption.

CPU checks include a real local policy subprocess/socket round trip with synthetic inputs, equality against the same adapter called directly, process/child cleanup, no-Docker dry-run, original action-order/resampling tests, and rejection of incompatible suites. They do not certify real checkpoint GPU inference, Isaac startup, full trajectories or all-suite acceptance. Historical Docker results and current native real-weight reload/source comparisons are separately scoped in [VALIDATION.md](VALIDATION.md). The current comparisons do not inherit historical full-rollout or rendering acceptance.

```bash
# Use NumPy and OmegaConf 2.3.0; Torch executes the native-checkpoint serialization checks.
python -B -m unittest discover -s portable/evaluation/tests -v
```


Shared environment installation can be retried with the same `sim`/`isaac` arguments plus `--resume` after a failed download or pip check. It requires this installer's `.dojo-evaluation-owner.json`, the same target, Python, prefix and requirements hash. Conda creation is not repeated; pip installation and validation are retried. Unowned environments and changed profiles are rejected. `--resume --dry-run` is read-only. This flag does not resume a model training checkpoint. Previously installed environments without the ownership marker can be used with their explicit Python path, but are not adopted by this installer; select a new `--project` to reinstall safely.


When reusing a model prefix, a `.dojo-setup.json` left at `status=created` is treated as an incomplete model-environment installation. Retry `tools/setup_training.py <model>` with the same original options plus `--resume`; the evaluation setup entry does not reinstall it or claim it is ready. Existing manual/legacy prefixes without that marker remain usable through their explicit Python paths. Completed installation still requires separate checkpoint and rollout validation.
