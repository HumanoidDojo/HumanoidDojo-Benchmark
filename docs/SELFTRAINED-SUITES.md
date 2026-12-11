# Evaluate your own Dex / Tac training outputs

Main uses `evaluate.py export` in the root README. This page covers separate five-finger and gripper training/evaluation contracts. **These new entries are still under acceptance; their presence does not mean all methods and suites have passed.** See the [acceptance matrix](../resources/acceptance-matrix.json).

## 1. Preserve the complete training output

Keep the full output directory: source binding receipt, actual completed steps, configuration, normalization, task text, tokenizer/text-cache inventory, and native weights. Do not copy only one `.pt` or `.safetensors` file or rename a step-2 directory as step 40,000.

- GR00T / FastWAM / π0.5 / XiaomiXR1 `native-v4` entries save `native/inference_assets/` after successful exit. `manifest.json` records actual steps; `task-bindings.json` retains original numeric task labels. If the overall training run fails, rank0 weights alone cannot be accepted through the successful-output entry.
- XR1 / Psi0 `wuji-postdit` and new `gripper-point` entries save `native-profile.json`, their own statistics, task text, and required CLIP caches inside the native checkpoint. They do not need old models' prompts.

Original formal configurations still use 40,000 updates. XR1 / Psi0 support `--stop-after-updates 2` to check actual initial training, saving, and loading. This control stops only after a complete optimizer update and invokes the original saver without changing the scheduler target to 2. `--diagnostic-mode loader/step` is a separate check, not formal initial training.

## 2. Select the matching entry

Follow the [five-finger guide](../runtime/suites/dex_tac/README.md) or [gripper guide](../runtime/suites/gripper/README.md) to install each suite's Conda runtime, scenes, controller, renderer, and scoring reader. They have separate state, action, and tactile contracts, not a shared robot dimension.

| Training output | Five-finger profile | Gripper profile |
|---|---|---|
| XR1 | `XR1-trained-wuji` | `XR1-trained-point-gripper` |
| Psi0 | `Psi0-trained-wuji` | `Psi0-trained-point-gripper` |
| GR00T | `GR00T-trained-native-wuji` | `GR00T-trained-native-gripper` |
| FastWAM | `FastWAM-trained-native-wuji` | `FastWAM-trained-native-gripper` |
| π0.5 | `pi05-trained-native-wuji` | `pi05-trained-native-gripper` |
| XiaomiXR1 | `XiaomiXR1-trained-native-wuji` | `XiaomiXR1-trained-native-gripper` |

For five-finger weights, choose `--suite dex` without touch or `--suite tac` for the corresponding tactile model. Gripper corresponds to Tac. XR1 / Psi0 gripper uses the new point66 branch; five-finger CNN weights are incompatible.

For GR00T / FastWAM / π0.5 / Xiaomi, `--resources` is the complete successful training output; checkpoints are read from their actual native save locations. XR1 / Psi0 five-finger uses its original resource layout and explicit `--checkpoint`; point-gripper `--resources` points directly to the actual checkpoint containing `native-profile.json`.

Generate XR1 / Psi0 five-finger resource directories from the repository's pinned sources and your processor without copying old server code directories. Use a fresh output:

```bash
python3 portable/conda_training/specialized/postdit/inference_source/prepare.py \
  --model XR1 --processor "$PROJECT/models/xr1/tokenizer" \
  --output "$PROJECT/runs/xr1-wuji-inference-resources"
python3 portable/conda_training/specialized/postdit/inference_source/prepare.py \
  --model Psi0 --variant postdit --processor "$PROJECT/models/psi0/foundation" \
  --output "$PROJECT/runs/psi0-wuji-inference-resources"
```

`prepare.py` only checks sources and binds paths; it does not load models. For XR1 evaluation, set `--resources` to the XR1 directory above and `--checkpoint` to this run's `train/checkpoint-N`; for Psi0 use its directory and `train/checkpoints/ckpt_N`. `--checkpoint-step N` must match the actual saved step. Preserve configuration, normalization, and CLIP caches from the full training output. These profiles also require the shared scene, renderer, SONIC, and scoring arguments below.

## 3. Declare the action clock and actual steps

Replace paths, tasks, and steps below with actual resources. Run with `--prepare-only` to check the entry first; remove it to execute the model, renderer, and physics.

For example, FastWAM five-finger:

```bash
python3 tools/evaluate_suite.py run \
  --suite tac --profile FastWAM-trained-native-wuji \
  --task S01 --trial 0 --checkpoint-step 50 \
  --execution h32-queue-hold-50hz \
  --resources /path/to/training-output \
  --policy-python "$PROJECT/envs/fastwam/bin/python" \
  --scenes /path/to/prepared-fivefinger-fixed-scenes \
  --render-bundle /path/to/prepared-fivefinger-render-assets \
  --sonic /path/to/prepared-fivefinger-sonic \
  --native-library /path/to/compiled/physics_snapshot.so \
  --sim-python /path/to/eval-wuji/bin/python \
  --renderer-python "$PROJECT/envs/eval-isaac/bin/python" \
  --renderer-runtime /path/to/prepared-original-isaac-runtime \
  --output "$PROJECT/runs/fastwam-own-wuji-prepare" --prepare-only
```

Use `python3 tools/evaluate_suite.py run --help` for current arguments; see the suite guides for shared resource downloads and complete run/rescore commands. New native-v4 five-finger profiles require their explicit execution schedule:

| Method | `--execution` |
|---|---|
| GR00T | `h64-queue-hold-50hz` |
| FastWAM | `h32-queue-hold-50hz` |
| π0.5 | `h16-queue-hold-50hz` |
| XiaomiXR1 | `h30-native30hz-queue-hold50hz` |

These are explicitly registered new native-v4 schedules, not claims of equivalence to all historical model timings. XR1 / Psi0 five-finger self-trained profiles retain their original execution without an extra `--execution`. Gripper retains original synchronous replanning every 10 control ticks, each model's native timebase, and original archived 12 Hz scoring samples.

Use the task_index mapping saved by training. The original gripper order is H05=0, I01=1, O03=2, R06=3; display order does not reorder model labels. Reports retain actual model prompts and benchmark task descriptions separately.

## 4. Review the measured acceptance scope

Loaders check all saved tensors, shapes, values, precision, and native processing. Short training outputs retain their actual N. Finite actions, real/zero tactile differences, independent closed loops, and scoring are recorded separately.

The actual Xiaomi Wuji Tac step-50 output passed strict loading of 1,153 tensors, predictions on current observations from four tasks, and a real policy socket check. Generated actions showed no visible difference between real and zero tactile inputs for those four observations; tactile effectiveness is not established. Original failures and pending checks remain in the matrix.

## 5. Quick check with 10 complete demonstrations

The current quick check uses 10 complete episodes, three optimizer updates, then reloads and predicts three times. Five-finger uses 10 episodes across four tasks in original order, allocated 3, 3, 2, 2; gripper also uses 10 total. Select existing 30 Hz / 50 Hz data independently without deriving one from the other. This covers the software chain; full closed-loop scoring and 40k convergence are recorded separately.

The four native-v4 methods first generate prepared_view following the original guide, then select 10 episodes. GR00T example:

```bash
"$PROJECT/envs/gr00t/bin/python" tools/prepare_smoke_data.py \
  --kind prepared --episodes 10 --source /path/to/complete/prepared_view \
  --output "$PROJECT/runs/gr00t-fivefinger-10ep-50hz"
```

In the section 9.2 training command, set `--prepared-data` to this new directory and `--steps` to `3`. Use the corresponding gripper prepared_view for tactile gripper. Xiaomi native-v4 uses a 30 Hz source view; the other three native-v4 methods use 50 Hz. The generator preserves original arrays, videos, and numeric labels, only remaps selected episode/global indices, and computes selected-data statistics with the original formula. The private training copy binds its count check to 10 via an explicit receipt; full-data recipes and source bytes remain unchanged.

XR1 / Psi0 five-finger reads four raw repositories. XR1 selects 50 Hz below; for Psi0, set `--fps` to 30 and use existing 30 Hz sources:

```bash
python3 tools/prepare_smoke_data.py --kind collection --episodes 10 \
  --source "$DOJO_DATA_HOME/dataset/Humanoid-Tac/five-finger" \
  --tasks S01 S02 S03 S04 --fps 50 \
  --output "$PROJECT/runs/wuji-10ep-50hz"
python tools/train.py XR1 --specialized wuji-postdit --suite Dex \
  --data "$PROJECT/runs/wuji-10ep-50hz" --data-verification structure \
  --resource weights="$PROJECT/models/xr1/stage2" \
  --resource tokenizer="$PROJECT/models/xr1/tokenizer" \
  --stop-after-updates 3 --output "$PROJECT/runs/xr1-dex-10ep-step3"
```

`--stop-after-updates 3` retains the original 40,000-step scheduler and triggers native saving after update 3. The new point66 gripper branch uses `--specialized gripper-point --suite Tac`, raw source `Humanoid-Tac/gripper`, and tasks `H05 I01 O03 R06`. Each output must be new. Keep original-data manifest checks and full selected-view file SHA checks separately.

Neither NaN-free parameters nor three finite predictions establish tactile learning. A failed original trainer end check leaves the overall run failed; preserve the original assertion and exit code.

The original GR00T tactile check failure in the first three updates has a separate diagnosis: `Gr00tTrainer.get_train_dataloader` returns a sequential DataLoader without invoking the subclass's balanced sampler. Actual eight-GPU logs show zero tactile values in all first three batches; contact first appears at frame 306 for five-finger and 761 for gripper. The fusion output layer has gradients and small updates, but the first CNN layer's gradients and encoder parameter changes remain zero, triggering the original final assertion. Preserve this behavior; do not switch samplers, select contact batches, or remove assertions during refactoring. See the [actual gradient trace](../validation/simplification/GR00T-quick10-native3-gradient-trace-summary.json). A separately reconstructed balanced order is not the actual training order.
