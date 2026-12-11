# Additional XR1 / Psi0 gripper point66 training recipe

This is new support, not an already completed original gripper tactile baseline. Original Wuji72/104, no-touch training,
and CNN files are unchanged. This entry binds original model, loss, optimizer, scheduler,
augmentation, and saver code in separate private outputs, adding a gripper reader/repack, point encoder, and configuration bindings.

Inputs are existing official `Humanoid-Tac/gripper/{H05,I01,O03,R06}/{30,50}hz`: state 46,
action 78, and actual `observation.tactile.tacmap[66]`, ordered left33 + right33.
`[2,1,3,11]` is lossless packing of original records, not a physical regular grid. Read original
margin-contact depth already normalized to [0,1]; do not divide by 0.015 again, treat it as force, interpolate, or pad
to Wuji1536. Per-hand presence order is fixed and indicates sensor availability; zero contact remains available.

The new `PointTactileTokenEncoder` applies a shared MLP to each original taxel value, adds taxel/hand IDs,
and pools 33 points with four learned queries per hand into eight tokens required by the original post-DiT fusion module.
It assumes no physical adjacency from 3×11 layout. Original zero-initialized fusion, per-hand masks, and
original all-missing action baseline remain; the initial model cannot be claimed to have learned touch.

Two actual CPU checks passed on 2026-12-11: XR1 read 238,746 frames and produced
`[4,8,2048]` tokens for four actual contact inputs; Psi0 read 143,324 frames, preserving original 43→45/78→80 masks, and produced
`[4,8,1536]` tokens with the actual loader. Both original batch 16/workers4 loaders passed. No full-model
neural forward, optimizer update, or save/reload was performed in this CPU precheck. See `XR1-Tac-gripper-added-point-cpu-preflight.json`
and `Psi0-Tac-gripper-added-point-cpu-preflight.json`.

Subsequent GPU software checks actually loaded original base weights for both methods, ran original loss on four tasks, 24 full
30×78 physical action predictions each, and one original backward without an optimizer or parameter updates.
XR1 preserved 811 same-shaped values from 815 applicable tensors and four original 32→46/78 zero extensions. Psi0's original 625 VLM
tensors matched original F32→BF16 loading elementwise; 335 head tensors were fully retained through original reconcile.
Original retired Stage1/latent prefixes, optional state-null, and new point/fusion parameters are listed separately.
Actual66 values and per-hand presence reached encoder/fusion; original zero-initialized gates remained zero.
Both methods had zero point gradients and nonzero gate out-projection gradients, consistent with the design. All four tasks'
real/zero/masked/zero-modulation/noTac-base actions matched elementwise; this does not establish learned touch.
See `XR1-Psi0-Tac-gripper-point-neural-summary.json`.
This zero-update check does not establish formal training, save/reload, or closed-loop scoring acceptance.

Formal recipes now explicitly support `--stop-after-updates N`: configuration and scheduler remain at 40,000,
with original formal loader, batch 128, seed, optimizer, precision, and accumulation. After N complete
updates, the original saver writes actual `checkpoint-N` / `checkpoints/ckpt_N`. Private AST
changes are recorded in `stop-control.json`; original source bytes are unchanged. CPU context and
complete-update→original-saver tests passed; these or the zero-update neural check do not establish new training save/reload
acceptance. Exports retain original saved statistics/typed configuration, adding original prompt/cache bytes and
an actual-step asset inventory. New point66 requires its matching independent native encoder/fusion loader.

| Recipe | Preserved data/model contract |
|---|---|
| XR1 | Original Main state 46 (including gravity), full action 78, 50 Hz, horizon 30; original 32-dimensional projections zero-extend under original rules |
| Psi0 | Extract body29 and thumb-first virtual hands14 by name to 43, then original Main padding to 45; full action 78 pads to 80 with final two loss dimensions masked; 30 Hz, horizon 30 |

Both recipes retain eight-GPU batch 128 and the 40,000-step schedule. XR1 retains original Tac full-model F32 parameters/BF16 AMP
and ZeRO2; Psi0 trains the original action head with frozen VLM and BF16 AMP. Original Psi0 80/45/h30 head dimensions
remain. Audit every original base-weight reconciliation; only new
point/fusion and original optional state-null entries are allowed. Base parameters must not be silently skipped.

```bash
# Prepare each method's Conda, then check data, original loader, and new modules in a fresh output.
python tools/train.py XR1 --specialized gripper-point --suite Tac \
  --project /absolute/workspace --env-prefix /absolute/envs/xr1 \
  --data /absolute/datasets/Humanoid-Tac/gripper \
  --resource weights=/absolute/models/XR-1-Stage2 \
  --resource tokenizer=/absolute/models/paligemma-3b-pt-224 \
  --output /absolute/runs/new-xr1-point-cpu --check-env

python tools/train.py Psi0 --specialized gripper-point --suite Tac \
  --project /absolute/workspace --env-prefix /absolute/envs/psi0 \
  --data /absolute/datasets/Humanoid-Tac/gripper \
  --resource weights=/absolute/models/psi0-foundation \
  --resource clip=/absolute/models/clip-vit-large-patch14 \
  --output /absolute/runs/new-psi0-point-cpu --check-env
```

Default checks use the official raw inventory; explicit `--data-verification structure` records skipped full SHA checks.
CPU checks read actual state/action/touch from all 200 episodes, retain original statistics, and verify
four-task contact samples, original batch 16/workers4 loader, full action masks, and eight-token fusion.
They load no full model weights, execute no model neural forward, and use no GPU; CPU acceptance is not training acceptance.

For formal execution use the same command without `--check-env`, choose a fresh output, and explicitly set
`--gpus 0,1,2,3,4,5,6,7`. The entry rejects changing the 40,000-step schedule to steps2 and retains native final layouts:
XR1 `train/checkpoint-40000`, Psi0 `train/checkpoints/ckpt_40000`. Checkpoints include new
encoder/fusion parameters and point recipe/statistics/contracts needed for restoration; the old Wuji loader cannot treat them as the same model.
Formal training, actual weight loading, save/reload, and scoring each need measured evidence.
