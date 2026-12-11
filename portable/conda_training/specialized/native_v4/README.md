# Original native Wuji / Gripper / Real training sources

This directory restores the server's original GR00T, FastWAM, π0.5, and XiaomiXR1 suite trainers, plus
the original Beijing XR1 Real46 branch, exposed through `tools/train.py --specialized native-v4`. The launcher invokes
original trainers, organizing only Conda, resource paths, and process startup.

`XR1 --suite Real` selects original `BeijingXR1`, not XiaomiXR1 or the new 43-dimensional extension.
Original Real46 uses 30 Hz, state 46/action 78, horizon 30,200 episodes, and eight-GPU batch 128,
retaining the original 40,000-step scheduler, early-stop arguments, and saving. The actual original 40,000-step model and result/input
contracts were found; all 116 shared XR sources match the original server files. An audit of the old scaffold alone
does not establish the absence of an original XR1 Real implementation. See exact origins in
`validation/simplification/Real-XR1-original-native46-baseline-identity.json`.

The original 46 entry passed four-task CPU preflight over200 episodes/187,929 frames in a separate XR1 Conda.
The XR1 alias raw preparation command also ran:424 original input SHA values matched, and 200 episodes /
187,929 frames produced600 arrays,200 Parquet tables, and six metadata categories fully matching the original view.
See `XR1-Real46-raw-prepared-receipt.json`; this step loads no model and uses no GPU.
All815 BF16 tensors of the existing40,000-step output strictly reloaded, with zero ignored tensors or new dimension expansions. Original FP32
rotary buffers remain. Original select_action on actual four-task observations produced finite full 30×78 physical actions;
repeated identical inputs/noise matched elementwise. This software check used zero optimizer updates and does not establish fresh training,
physical deployment, or scoring acceptance. See `Real-XR1-original-native46-existing40000-prediction-v2.json`.

The original model uses relative tokenizer path `../pretrained`; private directories retain actual adjacent source/pretrained
layout. Do not symlink only the source directory elsewhere and change cwd semantics. All116 source bytes remain original;
tokenizer logic is not modified to bypass path issues.

### Original XR1 Real46: start from existing raw data

No prepared directory from the old server is needed. Use the method's own Conda to invoke the original Real converter,
reading downloaded30 Hz four-task data into a new private view without resampling or new splits. canonical-info
is the small official H05 joint-order JSON and must be supplied even when downloading only Real data.

```bash
python tools/prepare_training_data.py XR1 --suite Real \
  --env-prefix /absolute/envs/xr1 \
  --raw-data /absolute/datasets/Humanoid-Real/maching \
  --canonical-info /absolute/datasets/Humanoid-Tac/gripper/H05/30hz/meta/info.json \
  --output /absolute/prepared/new-xr1-real46

python tools/train.py XR1 --specialized native-v4 --suite Real \
  --project /absolute/workspace --env-prefix /absolute/envs/xr1 \
  --legacy-root /absolute/workspace \
  --resource runtime=/absolute/native-runtime/ffmpeg6 \
  --resource weights=/absolute/models/XR-1-Stage2 \
  --resource tokenizer=/absolute/models/paligemma-3b-pt-224 \
  --prepared-data /absolute/prepared/new-xr1-real46/job/data/real_30hz \
  --data-verification structure --output /absolute/runs/new-xr1-real46-check --check-env
```

Here `--legacy-root` is only a local resource root. Code is prepared from hash-verified original repository sources,
without an old server directory copy; the three resource arguments may bind new download locations. For formal training remove
`--check-env`, select a fresh output, and pass eight GPU indices, retaining the 40,000-step schedule. Native early stopping with `--steps 2`
is only an explicit short check, not a40,000-step model. Dex/Tac reject
this Real46 alias and continue through their Wuji or new point entries.

`provenance.json` records per-file origins and SHA256 for **552 files,6,752,755 bytes**;153 reference files match hashes in the original 650-entry `code_manifest.json`. Other entries and OLD dependencies retain bytes from this retrieval without claiming historical pins. `OMITTED.json` lists no transfer omissions, but queues, results, data, weights, environments, and compiled binaries are intentionally excluded.

| Original implementation | Restored location | Scope |
|---|---|---|
| `dex_bench2dex_v4_16runs_20261205` | `source/dex_job/` | Four methods × Wuji/Gripper × touch/no-touch; original Bench2Dex post-DiT branch |
| `real_priority_3models_20261205` | `source/real_job/` | Original30 Hz Real training for FastWAM, π0.5, Xiaomi, and Beijing XR1, with auxiliary sources |
| `dex_real_fourmodels_16runs_20261204` | `source/real_groot_job/` | Original Real GR00T branch |
| Original OLD model dependencies | `source/dependencies/` | Original GR00T/Xiaomi sources, plus original FastWAM/OpenPI sources and configuration |

Original five-finger state/action dimensions are72/104; Gripper and Real use 46/78. Original Dex GR00T horizon is64, old Real GR00T40; other methods retain original settings. Do not use Main78 adapters or replace distinct OLD implementations with current Main code. Compared with existing frozen sources, OLD GR00T differs in five files, OLD Xiaomi in three files plus13 additions, all preserved separately.

See [model inputs and installation](../../../../docs/MODEL-INPUTS.md) for base weight downloads,
original FastActionDiT/XiaomiSonic80 conversion, native video Conda, and exact Adam extension installation.
Each step records origins and actual checks; CPU installation does not replace new GPU training acceptance.

## Unified Conda entry

Prepare the selected method's Conda, original prepared data view, and local weights. `--legacy-root` is a local copy of original resources; for other layouts, explicitly bind `--resource NAME=/absolute/path` or `--bindings` as described in `run.py`. Do not add another environment's site-packages to Conda.

### Prepare views from existing official raw data

The original training server's prepared directory is unnecessary. Invoke preserved original
`prepare_data.build(category,fps)` with an explicit CPU command; it reads existing30/50 Hz data without resampling or new splits.

```bash
python tools/prepare_training_data.py GR00T --suite Tac --variant fivefinger \
  --env-prefix /absolute/envs/gr00t \
  --raw-data /absolute/datasets/Humanoid-Tac \
  --canonical-info /absolute/datasets/Humanoid-Tac/gripper/H05/30hz/meta/info.json \
  --output /absolute/prepared/new-gr00t-tac
```

The input root must contain subdirectories expected by the original converter: five-finger uses `five-finger/S01..S04/{30,50}hz`;
gripper uses `gripper/{H05,I01,O03,R06}/{30,50}hz`. This guide uses the agreed
`Humanoid-Tac` tactile data root. Logical Dex and Tac five-finger share this data;
the training group determines whether touch reaches the model. `--canonical-info` is the original gripper state 46 joint-order metadata;
even five-finger-only downloads need this small JSON. Do not infer joint order from another dimensional contract.

Only original `BASE/SOURCE/JOB` and this explicit metadata read path are bound. Original converter handling of
episodes, frames, timestamps, fields, joint order, tactile validity masks, numeric ranges, and task labels
remains unchanged. Each raw input's size/SHA must match the restored original input manifest.
Output `prepared-receipt.json` identifies the training `prepared_view`, for example
`/absolute/prepared/new-gr00t-tac/job/data/five-finger_50hz`. Output must be fresh.

Original Dex/Tac recipes use 50 Hz for GR00T, FastWAM, and π0.5, and 30 Hz for XiaomiXR1;
no manual fps setting is needed. FastWAM/π0.5/Xiaomi Real input is original 200-episode
`Humanoid-Real/maching`; old GR00T Real uses original Dataset.v3 with 160 episodes,
not current200-episode data. Each Real version needs its matching original canonical metadata.

Prepare original FastWAM T5 embeddings separately; CPU view conversion and preflight do not encode text.
Create a separate empty cache directory, then run explicit single-GPU preparation:

```bash
mkdir /absolute/cache/new-fastwam-text
python tools/prepare_training_text.py --suite tac --variant fivefinger \
  --env-prefix /absolute/envs/fastwam \
  --legacy-root /absolute/original-resources \
  --prepared-data /absolute/prepared/fastwam/job/data/five-finger_50hz \
  --text-cache /absolute/cache/new-fastwam-text \
  --output /absolute/runs/new-fastwam-text-preparation --gpu 1
```

This invokes original `text_assets()` / `--text-only`, using the specified GPU and original T5 weights if embeddings are missing,
without policy training. Bind differing paths explicitly through `--resource foundation=...`, `weights=...`,
and `runtime=...`. Pass `--resource text_cache=/absolute/cache/new-fastwam-text` to training.
Incomplete caches cause an explicit rejection until preparation finishes. Numerical consistency of newly encoded text
still needs separate acceptance; a command's presence does not establish GPU generation acceptance.

Five actual CPU raw-preparation pipelines were checked: five-finger50 Hz231,618 frames, five-finger30 Hz138,986 frames,
gripper50 Hz238,746 frames, gripper30 Hz143,324 frames, each200 episodes. Each of these four matched all 1,000
array/contract SHA values,200 complete Parquet tables, and seven metadata categories. Real200 matched
187,929 frames,600 arrays,200 Parquet tables, and six metadata categories. All428 or424 raw input SHA values
matched original inventories, excluding only private absolute paths and prepared_at times. See
`validation/simplification/native-v4-raw-to-prepared-summary.json`.

The original old GR00T Real160 converter regenerated480 arrays and 160 Parquet tables exactly matching the original view,
but on-site view stats have additional fingerprint/timestamp fields and different mean/std values.
Strict metadata matching remains failed; neither converter nor original statistics was changed. Actual original GR
default percentile preprocessing matched elementwise for all 158,911 state/action rows (maxdiff 0 for both clipping options).
This only validates the checked default normalization path, not byte identity of stats files.
See `native-v4-raw-real160-live-stats-mismatch.json` and
`GR00T-Real160-default-normalization-comparison.json`.

Original/new GR00T five-finger tactile50-update comparisons and same-protocol original repeats used original eight-GPU/batch 128/BF16/
40,000-step scheduler and all tactile assertions.537/1,049 parameter tensors differed; both comparisons had maximum absolute difference
0.0001220703125. This limited short check is accepted at the observed same-protocol native variation scale; strict inequality remains recorded.
All1,049 exported tensors and original processor strictly reloaded. Original get_action on actual contact observations from four tasks
produced finite64×104 physical actions: actual/repeat and masked/zero-masked agreed; actual/zero-touch
actions visibly differed. This is offline action verification of a50-step output, not40k training, simulation, or scoring acceptance.
Reusable load/predict functions are in `groot_inference.py`, requiring matching OLD sources and environment.

Xiaomi five-finger no-touch also completed original/new two-update checks and an original repeat with original eight-GPU/batch 64/40,000-step scheduler,
saving all 1,135 tensors. Migration comparison differed in 713 tensors with maxdiff≈2.861e-6; original
repeat differed in 726 tensors with maxdiff≈1.967e-6. Both are small, but migration's maximum is about
1.455 times this repeat. Strict inequality remains; one repeat does not establish a statistical bound or long-training equivalence.
See `XiaomiXR1-Dex-fivefinger-native-variation-control.json`.

All1,135 BF16 tensors of the new output strictly reloaded independently, without base weights, missing-weight filling, or dimension expansion.
Original generate on actual four-task state 72/RGB produced full finite30×104 physical actions, with each same-noise
repeat matching elementwise. Reuse `xiaomi_inference.py` functions `load_native(checkpoint, device)`
and `predict_raw(policy, state=..., rgb=..., prompt=...)`. Read actual completed
steps from integrity/result; two updates are not40,000. This zero-update check did not execute closed-loop scoring.

```bash
# CPU key-dependency imports and actual four-task sample preflight, without model loading or GPU use.
python tools/train.py GR00T --specialized native-v4 \
  --suite Tac --variant fivefinger \
  --project /absolute/workspace --env-prefix /absolute/envs/gr00t \
  --legacy-root /absolute/original-resources \
  --prepared-data /absolute/prepared/five-finger_50hz \
  --data-verification structure \
  --output /absolute/runs/new-cpu-check --check-env

# Original formal recipe: eight GPUs, original batch/seed,40,000 updates.
python tools/train.py GR00T --specialized native-v4 \
  --suite Tac --variant fivefinger \
  --project /absolute/workspace --env-prefix /absolute/envs/gr00t \
  --legacy-root /absolute/original-resources \
  --prepared-data /absolute/prepared/five-finger_50hz \
  --data-verification structure \
  --output /absolute/runs/new-formal-run --gpus 0,1,2,3,4,5,6,7
```

`--suite Dex` selects original five-finger no-touch; `Tac --variant fivefinger|gripper` selects original tactile groups; `Real` selects `real_robot`. Real does not change hand type with `--variant`. The four models retain original frequencies, horizons, action dimensions, and trainers; prepared views are not interchangeable. Original Real GR00T uses 160 episodes; the other three use 200. The entry does not silently replace data recipes. Original configurations fix four tasks, so `--task`, `--config`, `--resume`, and `--prepare-data` are not currently accepted.

Omit `--steps` to retain40,000 updates. Explicit `--steps 2` stops only at positions supported by the original trainer, with a40,000-step scheduler. Short checks do not establish long training, convergence, or closed-loop equivalence. Output must be fresh; the launcher neither overwrites old experiments nor stops processes using GPUs.

`run.py` extracts only original `environment()` and `command()` AST, records audits, and preserves original libraries, caches, and flags without executing historical `launch.py` scheduling. Path binding uses the selected model's Conda Python; preflight subprocesses explicitly set `CUDA_VISIBLE_DEVICES=''`. Training still needs original eight-GPU full-batch memory.

## Prepare private paths only

Use **the selected method's Conda Python**. The tool checks all 552 sources before parsing only Python files relevant to that method/suite, avoiding another method's Python rewriting incompatible versions. It executes no original code, installs no environment, and starts no training, SSH, scheduler, or GPU.

```bash
/absolute/envs/fastwam/bin/python \
  portable/conda_training/specialized/native_v4/materialize.py \
  --model FastWAM --suite tac \
  --bindings /absolute/path/to/bindings.json \
  --output /absolute/path/to/new-private-source
```

`--suite` is `dex`, `tac`, or `real`; `--model` is one of the four methods above, plus the Real46-only
`XR1` alias. Output must be fresh and separate from original sources. Minimal `bindings.json` is `{}` for inspecting missing resources. Bind original paths to existing resources before execution, for example FastWAM:

```json
{
  "/gaozt-test1/projects/Wan2.2-TI2V-5B": "/absolute/models/Wan2.2-TI2V-5B",
  "/gaozt-test1/guoerxin/guobench/models/FastWAM/checkpoints": "/absolute/models/fastwam-checkpoints"
}
```

The tool reconstructs sparse original directory structure under `output/project/` using original `source` relative to `source_root`, automatically binding source_root to that private project. Original `BASE/'jobs'/...` then finds preserved OLD sources. Resource bindings match longest prefixes at directory boundaries; resources inside original source_root get private-project symlinks to explicitly supplied resources. The tool does not write link targets and refuses to overwrite restored sources.

Only path string values in private Python AST copies change, including original Hydra `key=/absolute/path` strings. Non-string AST fields are checked unchanged; each edit is recorded. Other source bytes remain original. Inspect `materialization.json` and `required-paths.json`; existence alone does not validate weights, ABI, or training contracts. Unbound paths may be normal system paths or missing resources.

## Original training entry examples

These examples show only original single-model entries, **not historical `launch.py`, queues, or remote schedulers**. Verify configuration, prepare original views, and bind resources first. Preserve original eight GPUs, batch, seed 292285, and schedule. Shortening `--steps` does not rewrite the 40,000-step scheduler.

```bash
V4_PYTHON=/absolute/envs/fastwam/bin/python
V4_PROJECT=/absolute/path/to/new-private-source/project
V4_JOB="$V4_PROJECT/jobs/dex_bench2dex_v4_16runs_20261205"
V4_RUN=/absolute/path/to/new-training-output
mkdir "$V4_RUN"
export DEX_GROUP=gripper_tactile RUN_OUTPUT="$V4_RUN"
export PYTHONPATH="$V4_JOB/fastwam:$V4_JOB:$V4_JOB/common:$V4_PROJECT/models/FastWAM/src:$V4_PROJECT/models/FastWAM"
"$V4_PYTHON" -m accelerate.commands.launch \
  --config_file "$V4_PROJECT/models/FastWAM/scripts/accelerate_configs/accelerate_zero1_ds.yaml" \
  --num_processes 8 \
  "$V4_JOB/fastwam/train.py" --group gripper_tactile \
  --output "$V4_RUN" --steps 40000 --checkpoint-every 5000
```

In the same original job, GR00T/Xiaomi use selected-environment `python -m torch.distributed.run --standalone --nproc_per_node=8 <job>/<groot|xiaomi>/train.py`, retaining `--group/--output/--steps/--checkpoint-every`. π0.5 runs `<job>/pi05/train.py` directly with its Conda Python and requires eight JAX devices. Tactile π0.5 also needs its original `reference/<five-finger|gripper>/pi05/overlay` ahead of original OpenPI sources. Real's three methods select `real_priority_3models_20261205`; Real GR00T selects `dex_real_fourmodels_16runs_20261204`, group `real_robot`.

Original preparers and `input_manifest.json` are preserved. Existing30/50 Hz data still require original model-view preparation and field/dimension/touch checks; an arbitrary directory cannot replace prepared `data/<category>_<fps>hz`. FastWAM also requires original `assets/fastwam_text` and original precomputation.

## Verified scope and further acceptance

New FastWAM/π0.5 self-trained native-run loaders are `fastwam_inference.py` and
`pi05_inference.py` functions `load_native(run_dir, device='cuda:0')` / `predict_raw`.
They read actual N from this run's `native/result.json` and original checkpoint, preserving original h32/h16,
full state 72/action 104 or state 46/action 78, without historical fixed40000 profiles. FastWAM requires
complete MoT/proprio keys and values, including tactile encoder/fusion; π0.5 uses original Orbax restore and
full graph with `remove_extra_params=False`, original EMA export, BF16 inference, and quantile processing.
After training, `native/inference_assets` copies this run's original statistics, task order/prompts, tactile contracts,
and T5 cache/tokenizer bytes with SHA checks, without re-encoding or resampling. CPU contract tests do not replace
actual GPU save/reload/action checks for new factories; each new output needs its own record.

- On2026-12-11, all 16 CPU preflights (four methods × Dex five-finger/Tac five-finger/Tac gripper/Real) passed actual dependency imports, one actual RGB/state/action sample per task, and Tac reads, without borrowing old `.venv` modules. See `validation/simplification/native-v4-suite-cpu-preflight.json`, retaining five initial missing-dependency failures and retries. Preflight builds no model and does not establish nonzero touch reaching the network, loading, or training acceptance.
- π0.5 explicitly adds the same restored `openpi-client/src`; Xiaomi Real adds original Dex's `torchdata` sources. Old Xiaomi's default environment also lacks that package, so this is explicit dependency completion, not a fully reproduced old environment.
- Original/refactored GR00T Dex five-finger each completed two updates and native final_model saving in the same Conda/eight GPUs/original batch/seed/scheduler. Both losses were1.24609375;203/1,031 tensors differed with maxdiff 5.960464477539063e-08. See `validation/simplification/GR00T-Dex-fivefinger-training-comparison.json`; this is not bit equality. Other suites' loading, tactile gradients, and training comparisons need separate acceptance.
- That refactored Dex final_model strictly reloaded through the original OLD model: all 1,031 tensors, BF16 dtypes, and saved values matched; the saved processor loaded. See `validation/simplification/GR00T-Dex-fivefinger-native-reload.json`. Tensors stayed on CPU; original FlashAttention construction required CUDA visibility but no CUDA context was created. No neural forward was run. Tac reload must first install original tactile heads and strictly load every encoder/fusion key.
- Original/refactored GR00T Tac five-finger each completed50 updates with original eight-GPU/batch 128/BF16/scheduler40000 and all tactile assertions. All eight ranks had nonzero CNN gradients, FP32 master and visible BF16 updates. Actual/zero/missing touch ablations and encoder reload passed. Both logged loss1.2537890625;537/1,049 tensors differed, maxdiff 0.0001220703125, with strict equality still false. Main two-step tests do not replace this protocol's tolerance acceptance. Both complete models strictly reloaded, including10 encoder/eight fusion tensors with saved values/dtypes. See `validation/simplification/GR00T-Tac-fivefinger-training-comparison.json` and matching `*native-reload-v1.json`. Earlier two-step checks triggered original unchanged-encoder assertions on both sides; failures remain and assertions were not relaxed.
- Original FFmpeg6 `libstdc++`, `LD_PRELOAD` / `LD_LIBRARY_PATH`, `MLP_WORKER_NUM=1`, `MAX_LENGTH=20000`, and per-run caches remain. Original GR mixed-environment TorchCodec and current Conda PyAV match pixelwise on four first frames, not complete videos.
- π0.5 also needs original CUDA compatibility libraries, `OPENPI_DATA_HOME`, and tokenizer copies. Xiaomi still uses logical name `Qwen/Qwen3-VL-4B-Instruct`, requiring correct `HF_HOME`/local caches; absolute path bindings do not populate that offline cache.
- `external-locks.json` lists original model, tokenizer, and native extension resources. Original Xiaomi requires
  this `fused_adam.so` SHA256:
  `68d7804878f0d07877e2e8bf76c5f39d8333a25fd7837ace6c56d0fa4b1278a4`.
  Project-derived pinned ZIP `humanoiddojo-xiaomi-native-adam-cp311-cu128-v1.zip` is prepared
  (3,067,133 bytes, exact original binary plus build sources/licenses). See its lock in
  `environments/conda/XiaomiXR1/native-v4-extension-lock.json`. It has not yet been uploaded to Releases,
  so it is not an available download attachment. After obtaining that exact ZIP, run:

  ```bash
  python tools/install_xiaomi_native_extension.py \
    --artifact /absolute/downloads/humanoiddojo-xiaomi-native-adam-cp311-cu128-v1.zip \
    --env-prefix /absolute/envs/xiaomixr1 \
    --runtime /absolute/native-runtime/ffmpeg6 \
    --output /absolute/resources/new-xiaomi-native-adam
  ```

  The installer verifies the pinned ZIP, all payloads, and original 68d binary, preserves sources/licenses, and checks ABI
  with an actual CPU import in the selected Conda. Its returned training argument is
  `--resource fused_adam=/absolute/resources/new-xiaomi-native-adam`, distinct from Main's
  `adam` resource name. Actual validation used Python3.11.18 / Torch2.8.0+cu128 / DeepSpeed0.18.9,
  without a CUDA context. This does not establish fresh GPU training acceptance for six environments. Original hash assertions remain;
  arbitrary rebuilt binaries cannot be claimed to satisfy the same original resource condition.
- Original preparers must still produce views. Current CPU preflight checks receipts, original metadata contracts, and four samples without new splits/resampling or claiming complete raw SHA verification. Unified entries require explicit `--data-verification structure` and reject presenting an unimplemented full manifest check as passed. Original inventories remain; use original preparer verification for complete checksums separately.
- Packages, native ABI, suite numerical behavior, base weights, and complete save/reload chains need separate verification. GR00T uses `gr00t`, not `groot`.
- Real acceptance currently covers software startup and offline data, without hardware connection or scoring. This entry starts no physical controller and adds no success protocol.

Origins and environment investigation are in `reports/simplification/specialized-source-audit.json`. Upstream terms remain unchanged; see this directory's `NOTICE.md`.
