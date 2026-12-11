# Original Real Psi0 training entry

This directory restores original Psi0 training from `realrobot_v3_maching_20261202`, separate from Main
and native-v4 Real. All 25 files (307,844 bytes) match the independent historical SHA values in `release/OMITTED.json`.
The original 105 shared Psi0 files are checked against `source_sha256.json`
and referenced directly from `benchmark/sources/models/Psi0` without duplicating the model.

The server's current `plan.json` differs from the historical pin, is listed in `OMITTED.json`, and was not restored as original source.
The launcher generates and identifies a single-machine resource plan in a new output using original
`psi0_defaults.json`, `audit_report.json`, and explicit paths. This generated plan is not a byte-for-byte copy of the original plan.

```bash
python tools/train.py Psi0 --specialized real-psi0 --suite Real \
  --project /absolute/original-resources \
  --env-prefix /absolute/envs/psi0 \
  --data /absolute/prepared/psi0/real_robot \
  --dataset-root /absolute/Dataset.v3/maching \
  --resource weights=/absolute/psi0-foundation \
  --resource clip=/absolute/clip-vit-large-patch14 \
  --output /absolute/runs/new-real-cpu-check --check-env
```

`--check-env` uses the selected Conda for CPU imports, original augmentation/cache hook installation, original shell
CLI generation and Tyro parsing, and original prepared-view checks. It does not build a model, update parameters, or connect hardware.
Default `--data-verification manifest` additionally verifies every original raw inventory file's SHA.
Explicit `--data-verification structure` records that full raw checksums were not checked. The original prepared
inventory's derived-file SHA values are still verified by original `validate_view()`.

Remove `--check-env` and choose a fresh output to request original formal training:
Dataset.v3, four tasks, 160 episodes, 158,911 frames, 30 Hz; original mapping pads state 43/action 78
to state 45/action 80, horizon 30; eight GPUs, global batch 128, 40,000 updates.
Original DDP, frozen VLM, action-head training, augmentation, optimizer, scheduler, and final-weights-only
saving remain. Original per-file host-RAM verification caching is preserved before training. The remote scheduler is not run.

The original job supports formal 40,000 steps or a separate original 50-step benchmark mode; only the formal recipe is exposed here.
It does not switch to two steps while claiming the scheduler is unchanged. V4's 200 Real episodes cannot silently replace this recipe.
That extension, arbitrary task mixes, and resume are not provided here.

Source restoration and Conda software/CLI, original prepared-view, and 630 original raw-file SHA prechecks completed;
see `validation/simplification/Real-Psi0-original-conda-preflight.json`.
Fresh 40,000-step training through this entry has not run.
Existing Real checkpoint service loading has separate evidence and does not establish new training acceptance.
This directory adds no automatic Real scoring and starts no physical controller or robot.
