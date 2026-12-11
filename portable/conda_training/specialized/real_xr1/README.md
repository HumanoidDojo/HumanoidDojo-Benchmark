# Additional XR1 Real training integration

This is an explicitly optional **new 43-dimensional recipe**. The original repository also has a complete native-v4 BeijingXR1
(Beijing Open-X-Humanoid XR1) Real46 recipe and an existing 40,000-step output. Prefer its original behavior entry:

```bash
python tools/train.py XR1 --specialized native-v4 --suite Real \
  --project /absolute/workspace --env-prefix /absolute/envs/xr1 \
  --legacy-root /absolute/original-resources \
  --prepared-data /absolute/prepared/real_30hz \
  --data-verification structure --output /absolute/runs/new-original-real46 --check-env
```

The rest of this guide describes only the new 43-dimensional extension, without a complete original baseline for **the same 43-dimensional configuration**.
The earlier audit examined only the XR1 scaffold in the old Real/Psi0 job and missed the complete native-v4 46-dimensional branch.
Historical failures and diagnostics remain; see the correction in `Real-XR1-original-native46-baseline-identity.json`.
The old `xr1_config()`
retains a recipe scaffold with 30 Hz, horizon 30, seed 292285, eight GPUs, batch 128, lr1e-4, and 40,000 updates.
Its reader, normalization assets, and executable were inactive in that job. This does not mean
the entire repository lacked an XR1 Real implementation.

This entry reuses frozen XR1 model, loss, AdamW, scheduler, statistics, action chunk padding,
video decoding, and saving, leaving the frozen H01 reader unchanged. A new reader uses existing official 30 Hz data,
50 episodes per task, 200 total. This differs from the old inactive 160-episode recipe and is explicitly recorded in
`recipe_provenance`, without claiming silent equivalence to old behavior.

Following the original Real client and `pack_psi_state()` contract, select body29 by joint name from state 46,
then append thumb-first virtual hands (seven values each) to form 43 dimensions, explicitly removing gravity3. Preserve action 78
as full motion64 + left7 + right7. Recompute normalization on selected Real data using original XR1 population mean/std,
without Main/H10 statistics. Expand original 32-dimensional pretrained projections to state 43/action 78
using XR1's original strict matching and zero-extension rules.

```bash
# Check the separate Conda environment, complete official raw inventory, actual data, and original model configuration first.
python tools/train.py XR1 --specialized real-xr1 --suite Real \
  --project /absolute/workspace --env-prefix /absolute/envs/xr1 \
  --data /absolute/datasets/Humanoid-Real/maching \
  --resource weights=/absolute/models/XR-1-Stage2 \
  --resource tokenizer=/absolute/models/paligemma-3b-pt-224 \
  --output /absolute/runs/new-real-xr1-cpu --check-env

# Train the same explicit new recipe with a different, fresh output directory.
python tools/train.py XR1 --specialized real-xr1 --suite Real \
  --project /absolute/workspace --env-prefix /absolute/envs/xr1 \
  --data /absolute/datasets/Humanoid-Real/maching \
  --resource weights=/absolute/models/XR-1-Stage2 \
  --resource tokenizer=/absolute/models/paligemma-3b-pt-224 \
  --output /absolute/runs/new-real-xr1-formal --gpus 0,1,2,3,4,5,6,7
```

The immediate children of `--data` must include `drawer_pick_toy`, `kneel_pick_toy_to_basket`,
`place_cushion_on_chair`, and `throw_trash_long_dis`, each containing `30hz/`. By default all 424 official
input-file SHA values are checked. `--data-verification structure` explicitly skips full file hashes;
the report does not call that a full raw check. Preserve original task text and sampling rate without new splits.

The added recipe binds the original entry's sole seed 42 call to the declared scaffold seed 292285,
recorded in the AST audit. Loss, optimizer, scheduler, and saver function bodies are unchanged. Formal training retains original
XR1 full-model eight-GPU batch 128 and 40,000 updates, with no two-step scheduler shortcut. Saving uses native
`train/checkpoint-40000/pretrained_model/model.safetensors`, preserving optimizer
and RNG state. Inference loading, actual checkpoint save/reload, and formal training need separate acceptance.

Actual CPU checks read all official 200 episodes / 187,929 frames, checked first/last RGB, state, full actions,
and chunk padding for four tasks, recomputed statistics, built the original 43/78/h30 meta-device architecture,
and serialized configuration. All 424 official input SHA values passed. CPU checks do not load complete pretrained weights.

A separate single-GPU neural check strictly loaded 815 state tensors: 811 same-shaped tensors matched
pretrained values elementwise; retained parts of four original projections matched and new regions were exactly zero.
No missing parameters were randomly filled. Original loss and full 30×78 physical actions were finite on all four actual task samples.
Original loss.backward on the first sample under original BF16 training autocast produced 807 finite gradient tensors,
with nonzero gradients in all four expanded regions. Seven original parameters had no gradient; their full list is preserved. Parameters remain original F32,
native action inference uses no extra autocast, and nonpersistent rotary buffers remain F32.

```bash
# Optional: reuse the new CPU-checked directory for single-GPU weights / actual loss / action verification.
# --backward additionally checks batch1 gradients without creating an optimizer or applying updates.
python portable/conda_training/tests/verify_real_xr1_neural.py \
  --cpu-run /absolute/runs/new-real-xr1-cpu \
  --output /absolute/runs/new-real-xr1-neural.json --gpu 1 --backward
```

This single-GPU check created no optimizer and changed no parameters; measured peak allocated/reserved memory was 29.05/31.18 GiB.
It does not establish eight-GPU batch 128 formal training, actual checkpoint save/reload, or 40k convergence. The first diagnostic script
was rejected early because a temporary float64 action array did not match the accepted sample SHA. After matching the original reader's
float32 dtype, all four sample SHA values and neural checks passed without changing the reader or model.
See `validation/simplification/Real-XR1-added-native-neural-v2.json` and the corresponding weight audit.
Real does not connect hardware or execute scoring.
