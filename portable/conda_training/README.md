# Native Conda training entry

The six model workers and their losses, optimizers, normalization, sampling,
precision and action horizons are unchanged from the accepted H10 delivery.
Each invocation trains one Main task with its existing recorded frame rate.

```bash
python tools/setup_training.py XR1
python tools/train.py XR1 --task O03 --steps 40000 --gpus 0,1,2,3,4,5,6,7
```

The default remains H10 with two updates and the original accepted configuration
in `configs/conda-h10/`. Identical copies are in `configs/smoke/`.
`configs/train/` extends those same configurations to 40,000 updates and a
1,000-update checkpoint interval; these are configuration starting points, not
new GPU validation or a claim of reproducing the archived paper recipes.
All other hyperparameters remain unchanged. Select one explicitly:

```bash
python tools/train.py XR1 --config configs/train/XR1.json --task O03
```

`--task` accepts H01-H10, O01-O10, R01-R10 and I01-I10. The launcher finds the
existing task under `data/dataset/Humanoid-Main%20/<scene>/<task>/<fps>hz`.
Use `--dataset-root /existing/dataset` for another download location, or
`--data /existing/task/50hz` for a task root. Psi0 reads the existing 30 Hz data;
the other five existing adapters read 50 Hz. No new split or resampling is
performed. Numeric `task_index`, instructions and episode contents are preserved
by the model views; the selected public task must match the recorded instruction.
Model-specific field packing, padding and normalization remain necessary.

The default checksum verification uses `datasets/v1.0/` even with `--data`.
For explicitly supplied local data following the same Main task and action78
contract, `--data-verification structure` performs schema/task checks and the
model's existing data preflight, and records that benchmark hashes were not
verified. This does not allow an incompatible embodiment or touch schema.

An environment installed elsewhere can be selected with
`--env-prefix /existing/conda/prefix`. `--output` selects a new run directory.
`--check-env` checks imports/GPU operations without requiring dataset or weights.

After training, `checkpoint-manifest.json` identifies the native artifact,
configuration, initial model resources, task and action contract. The checkpoint
format is retained. A successful training process does not certify that an
evaluation adapter can reload the artifact; that must be tested separately.

## Current limits

- The reference repository's six H10 two-update smoke runs do not certify this
  refactor's numerical equivalence. Current real paired results, including
  unresolved strict comparison failures, are in
  [the verification record](../../docs/SIMPLIFICATION.md). CPU routing and
  conversion checks do not prove long-run training.
- Resume is explicitly rejected. Native recovery state is retained when the
  original trainer saves it, but end-to-end launcher recovery has not been
  validated.
- The default Main entry explicitly rejects Dex, Tac and Real. An opt-in
  [restored XR1/Psi0 Wuji branch](specialized/postdit/README.md) is available for
  the original four-task state72/action104 recipe, pending fresh GPU acceptance.
  Original GR00T/FastWAM/pi05/Xiaomi Dex/Tac/Real sources and a private path
  materializer are also [restored separately](specialized/native_v4/README.md),
  without claiming unified launcher or fresh GPU acceptance. Fivefinger
  state72/action104 and tactile inputs require their original contracts and
  weights; they must not be silently mapped onto Main action78. Real data is
  30 Hz and needs separate adapter/robot validation.
- StarVLA and OpenWAM remain method archives, without runnable Conda training
  adapters. They are not choices of this launcher.
- Multi-task mixtures are not implemented by this entry. A public task ID does
  not rewrite model numeric task indices or change the original task ordering.

The native conversion regression includes a frozen copy of the pre-refactor
converter under `tests/fixtures/`, solely to compare the existing 50-episode H10
output byte for byte. It also tests non-50 episode inputs without dropping rows
or altering actions or numeric task labels.
