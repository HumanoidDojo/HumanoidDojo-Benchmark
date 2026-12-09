# π0.5 (OpenPI) Isolated Container Training & Reload Entrypoint

This module provides isolated container conversion, diagnostic training, checkpoint saving, and strict reload verification for `π0.5` on Dataset (v1.0) without redistributing model weights.

## 1. Pinned Inputs

- **OpenPI & LeRobot Sources**: Pinned to archived `OpenPI` commit `a8f841ef8aa1a7fc04156cf49f68977fd3750d51` (`policies/pi05/source-files.json`) and `LeRobot` commit `0cf864870cf29f4738d3ade893e6fd13fbd7cdb5` (`source-supplement.json`, 18 SHA-256-verified upstream modules).
- **Foundation Weights & Tokenizer**: `weights-files.json` (~12.44 GB) and `tokenizer-files.json` pin official GCS object generations, sizes, and SHA-256 checksums for local user acquisition.
- **Container Environment**: `Dockerfile`, `environment-files.json`, and `requirements.lock` pin all Python packages for offline installation (`pip check` enforced).

## 2. Isolation & Data Contract

- `run.py` enforces `python3 -I -B`, `--network=none`, read-only root/input mounts, immutable image digests (`sha256:...`), and fresh output directories disjoint from `$HOME`, Conda, and raw dataset trees.
- Uses all 50 demonstrations per task (`50 Hz`; `34,322` frames on `H01`). Maps `46`-D state to `43` ordered joint angles (excluding gravity) and `78`-D action (`64` SONIC motion tokens + `7` left hand + `7` right hand) padded internally to `80`-D with action horizon `16` and max token length `256`.
- Standard benchmark recipe: global batch `128`, `40,000` steps (`--steps 50` / global batch `8` across 8 GPUs for quick container diagnostics).

## 3. Execution Sequence

Set `REPO` and `WORK` to disjoint absolute paths, `IMAGE` to the verified `sha256:...` image digest, and save the verified dataset file manifest to `$WORK/binding/data.json`:

```bash
python3 -I -B "$REPO/portable/pi05/fetch_inputs.py" --repo "$REPO" --bundle tokenizer --output "$WORK/tokenizer" --receipt "$WORK/binding/tokenizer.json"
python3 -I -B "$REPO/portable/pi05/fetch_inputs.py" --repo "$REPO" --bundle weights --output "$WORK/weights" --receipt "$WORK/binding/weights.json"
python3 -I -B "$REPO/portable/pi05/run.py" convert --repo "$REPO" --data "$WORK/data" --binding "$WORK/binding" --tokenizer "$WORK/tokenizer" --output "$WORK/convert" --image "$IMAGE"
python3 -I -B "$REPO/portable/pi05/run.py" probe --repo "$REPO" --output "$WORK/probe" --image "$IMAGE" --driver-bundle "$DRIVER"
python3 -I -B "$REPO/portable/pi05/run.py" train --repo "$REPO" --data "$WORK/data" --binding "$WORK/binding" --tokenizer "$WORK/tokenizer" --weights "$WORK/weights" --output "$WORK/train" --image "$IMAGE" --driver-bundle "$DRIVER" --steps 50
python3 -I -B "$REPO/portable/pi05/run.py" reload --repo "$REPO" --data "$WORK/data" --binding "$WORK/binding" --tokenizer "$WORK/tokenizer" --checkpoint "$WORK/train/checkpoints/H01_v4/diagnostic50/50" --output "$WORK/reload" --image "$IMAGE" --driver-bundle "$DRIVER"
```
