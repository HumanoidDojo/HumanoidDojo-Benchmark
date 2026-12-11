# Real software and offline data checks

Real acceptance covers software startup, offline data, collection software, and training entries. Commands here only read
existing data; they do not connect a robot, start a model/GPU, or compute Real task success rates.
`prepare.py` prepares original software and calibration in a private directory with per-file identities. See [Real deployment](../../docs/REAL.md) for startup comparisons and model service checks.

## Check existing four-task data

1. Enter the repository, activate a Conda environment with NumPy and PyArrow, and verify
   `ffmpeg -version` and `ffprobe -version` work. Weights and Docker are not required.
2. Locate the `maching` directory. It must directly contain these four subdirectories, each with
   `30hz/meta`, `30hz/data`, `30hz/videos`:

   ```text
   drawer_pick_toy/
   kneel_pick_toy_to_basket/
   place_cushion_on_chair/
   throw_trash_long_dis/
   ```

3. Choose an output directory that **does not yet exist**, then run:

   ```bash
   python -I -B portable/real/check_data.py \
     --dataset-root /absolute/path/to/Humanoid-Real/maching \
     --output /absolute/path/to/new-real-data-check \
     --workers 2
   ```

   `--dataset-root` points to the four tasks' shared `maching` parent. `--workers` controls CPU
   video decoding concurrency, from 1 to 4. The command checks the existing 200 episodes without splitting training data,
   resampling, or modifying original files.

4. Read `verification.json` in the output directory. `status: passed` means:

   - 50 episodes per task, native 30 Hz, state 46, action 78;
   - finite numeric fields for every frame, with original field order, episode/frame/global/task indices, and timestamps;
   - complete CPU decoding of all 200 videos, with frame counts matching their numeric data.

   `episodes.json`, `videos.json`, and `input-identities.json` preserve itemized checks and file SHA values.
   Data acceptance does not establish training, policy inference, hardware operation, or scoring acceptance.

## Compare native data converters

This additional maintainer check requires an **independently preserved, byte-unchanged** original converter and adjacent
`common.py`, plus the matching restored repository sources. Both copies are verified against original
`native_v4/provenance.json` SHA values; the same file cannot serve as both before and after.
Reference sources may be stored anywhere; old server absolute paths are not required.

```bash
python -I -B portable/real/check_data.py \
  --dataset-root /absolute/path/to/Humanoid-Real/maching \
  --output /absolute/path/to/new-real-data-and-converter-check \
  --converter-before /absolute/path/to/frozen-reference/prepare_data.py \
  --converter-after portable/conda_training/specialized/native_v4/source/real_job/prepare_data.py \
  --converter-provenance portable/conda_training/specialized/native_v4/provenance.json \
  --converter-base /absolute/path/to/original-resource-tree
```

`--converter-base` must contain the original field-order reference
`dataset_v4_clear/dex/gripper/H05/30hz/meta/info.json`. The original converter reads this resource;
its field names must not be substituted. The report records its SHA. Without this argument, original `BASE` remains.

The converter only creates views in a new directory, explicitly binding `SOURCE`, `JOB`, and optional `BASE`
while preserving original numerical processing. Comparisons cover all NPY, Parquet, metadata, and original video links; only private
output prefixes and `prepared_at` wall-clock times may differ. Original training membership, frequency, task fields, and frame counts
remain unchanged. Missing dependencies/resources, source hash mismatches, or numeric differences fail that acceptance run.
