# Restored XR1/Psi0 Wuji branch

This opt-in entry restores the original four-task S01-S04 state72/action104
training code and post-DiT tactile branch, without modifying the six accepted
Main workers. Source hashes and original license/hold dispositions are preserved
in `provenance.json` and `NOTICE.md`. This is a local restoration pending upstream
license review and fresh GPU acceptance, not a public-ready release claim.

```bash
python tools/train.py XR1 --specialized wuji-postdit --suite Dex \
  --dataset-root /existing/dataset --prepare-data
python tools/train.py Psi0 --specialized wuji-postdit --suite Tac \
  --dataset-root /existing/dataset --dry-run
```

The existing datasets are read directly from
`<dataset-root>/Humanoid-Tac/five-finger/S01..S04/{30,50}hz`. Here the on-disk
collection name is historical; the logical `--suite` is recorded separately.
Use `--data /existing/five-finger` to provide that collection root explicitly.
Default execution checks existing files against the pinned v1.0 checksums.
`--data-verification structure` explicitly records that hashes were not checked.
No new split or rate conversion is performed. Each source must contain its
original 50 episodes; the original XR1 reader also requires 231,618 total frames.
The tactile contract must be byte-identical across all four task roots.

XR1 uses the existing 50 Hz data, horizon30, full-model fine-tuning and its
original DeepSpeed/precision choices. Psi0 uses 30 Hz, horizon64, action-header
fine-tuning with the VLM frozen, and the original native DDP training loop.
The entry retains the original eight-GPU, batch128, 40,000-update recipe.
It does not claim support for arbitrary new task mixtures or resume.

`--stop-after-updates N` is a separate bounded **formal** execution control.
It retains the configured40000 target, original scheduler, seed, formal loader,
precision, full batch and optimizer. A guarded private AST copy changes only
the completed-update loop boundary and native save trigger; `stop-control.json`
records each original/derived SHA and exact context. The original archived files
are unchanged. Saving atN uses `checkpoint-N` / `checkpoints/ckpt_N`, with actualN
recorded independently of the40000 target. This control has CPU tests; a fresh
GPU formal first-batch/save/reload result must be recorded separately.

The completion exporter preserves the native saved normalization and typed run
configuration, and copies the run's unchanged CLIP cache and four exact training
prompts into small inference assets. It never re-encodes CLIP or substitutes the
historical40000 artifact's prompt/cache. For Psi0 the independent self-trained
API is `inference_source/psi_postdit_policy.py::load_selftrained_policy`:
first call `prepare_model_view(train_dir, ckpt_N/clip.pt, fresh_view,
training_step=N)`. A single guarded AST binding selects nativeckpt_N in the
original outer loader; no checkpoint40000 alias is created. The legacy pinned
40000 API remains available. The added point66 recipe needs its distinct loader.

For explicit bounded checks, use `--diagnostic-mode validate`, `loader`, or
`step`. `--check-env` selects `validate`. Validate and loader run with
`CUDA_VISIBLE_DEVICES=''`; step requires the original eight GPUs and batch128.
The native configuration remains at 40,000 updates. Step selects the original
diagnostic contact examples from `overlay/data_audit.json`, with its original
sample repetition, and performs one original optimizer update. It is not the
formal first batch, a shortened formal run, or evidence about 40,000-update
convergence. Original source files are not edited; for tactile diagnostics the
driver retains the original formal entry's fusion installation and changes only
its final mode dispatch in memory. The audit JSON was restored byte-for-byte
against the independent historical `release/OMITTED.json` hash.

```bash
python tools/train.py Psi0 --specialized wuji-postdit --suite Tac \
  --data /existing/five-finger --env-prefix /absolute/envs/psi0 \
  --resource weights=/existing/psi0-foundation \
  --resource clip=/existing/clip-vit-large-patch14 \
  --diagnostic-mode loader --output /absolute/runs/new-loader-check
```

Default pinned manifest checks still apply. Explicit `--data-verification
structure` records that full raw-data checksums were not verified. Each command
uses a new output directory and saves its original diagnostic report separately
from formal checkpoint manifests. Component/head roundtrip flags in the original
step report do not imply a full native model reload.

Environment prefixes default to the existing `envs/xr1` / `envs/psi0`;
`--env-prefix` may select an explicit independently installed Conda prefix.
Initial weights default to the same paths as the Main examples. Override local
resources explicitly, for example:

```bash
python tools/train.py XR1 --specialized wuji-postdit --suite Dex \
  --data /existing/five-finger \
  --resource weights=/existing/XR-1-Stage2 \
  --resource tokenizer=/existing/paligemma-tokenizer \
  --gpus 0,1,2,3,4,5,6,7
```

Psi0 resource keys are `weights` and `clip`. `--suite Dex` selects the original no-tactile entry; `--suite Tac` selects
tactile input and post-DiT fusion. Optional `--tactile off/on` must agree with
the selected suite; contradictory metadata is rejected. An optional
`--config` must be an original-style native Wuji configuration, not a Main JSON.
`--prepare-data` computes original population/min-max statistics and materializes
the source overlay without starting training. `--dry-run` validates metadata,
resource paths and environment location without loading a model.

The entry has restored code and CPU checks, but has not passed a fresh full
specialized GPU training/reload/evaluation run. Existing original40000 XR1/Psi0
Wuji exports have complete saved-weight and real four-task prediction evidence;
that is separate from freshly training a new checkpoint. A new training manifest
records action104 and does not mark evaluation reload as validated until that
actual artifact passes its matching native adapter. Main action78 adapters reject
the Wuji104 schema.

The 2026-12-11 CPU acceptance ran validate and the original production loader
for XR1/Psi0 with both Dex and Tac: all eight cases passed, at batch16 and four
workers, with the native 40,000-update configuration retained. See
`validation/simplification/postdit-cpu-diagnostics.json`. No model or optimizer
was constructed. The consumed XR1 mean/std and Psi0 bounds statistics matched
the original assets exactly. The statistics generator also retains the original
q01/q99 fields; a separate real-data recomputation matched all twelve original
Psi0 statistics arrays exactly, recorded in
`validation/simplification/postdit-psi0-statistics-comparison.json`.
