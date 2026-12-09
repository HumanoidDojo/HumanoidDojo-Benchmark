# XR-1 Isolated Container Training & Reload Entrypoint

This module provides isolated container data-view validation, `bf16` ZeRO-2 training, and strict checkpoint-reload verification for `XR-1` on Dataset (v1.0) (`50 Hz`, 50 episodes/task, `46`-D state including gravity, `78`-D action, chunk length `50`). No foundation or fine-tuned weights are redistributed.

## 1. Building the Offline XR-1 Container Image

First build the base Python/CUDA image and `psi0-image.json` receipt following [`portable/psi0/gpu/README.md`](../psi0/gpu/README.md), then assemble and build the offline `XR-1` image (`Python 3.11`, `PyTorch 2.7`, `Transformers 4.49`, `DeepSpeed 0.17.6`, `positional-encodings 6.0.3`):

```bash
mkdir "$WORK/xr1-build"
for file in Dockerfile requirements.lock deepspeed.lock environment-files.json system-files.json verify_artifacts.py patch_deepspeed.py .dockerignore; do
  cp "$REPO/portable/xr1/$file" "$WORK/xr1-build/$file"
done
/usr/bin/python3 -I -B "$REPO/portable/xr1/fetch_environment.py" --manifest "$WORK/xr1-build/environment-files.json" --output "$WORK/xr1-build/wheelhouse"
/usr/bin/python3 -I -B "$REPO/portable/xr1/fetch_environment.py" --manifest "$WORK/xr1-build/system-files.json" --output "$WORK/xr1-build/system-packages"
PSI0_IMAGE=$(/usr/bin/python3 -I -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["image_id"])' "$WORK/psi0-image.json")
docker --context default build --network none --pull=false --build-arg BASE_IMAGE="$PSI0_IMAGE" --iidfile "$WORK/xr1-build/image.id" "$WORK/xr1-build"
IMAGE=$(cat "$WORK/xr1-build/image.id")
```

## 2. Fetching Upstream Stage-2 Base Weights & Tokenizer

`XR-1` fine-tuning initializes from [`X-Humanoid/XR-1-Stage2`](https://modelscope.cn/models/X-Humanoid/XR-1-Stage2) plus the PaliGemma tokenizer/config:

```bash
python3 -I -B "$REPO/portable/xr1/fetch_inputs.py" --repo "$REPO" --bundle stage2 --output "$WORK/stage2" --receipt "$WORK/binding/weights.json"
python3 -I -B "$REPO/portable/xr1/fetch_inputs.py" --repo "$REPO" --bundle tokenizer --output "$WORK/tokenizer" --receipt "$WORK/binding/tokenizer.json"
```

Copy `h01-v4-files.json` to `$WORK/binding/data.json` after verifying the downloaded `H01/50hz` directory (all 106 files are re-verified by SHA-256 on launch).

## 3. Running Probe, Conversion, Training, and Reload

```bash
python3 -I -B "$REPO/portable/xr1/run.py" probe --repo "$REPO" --image "$IMAGE" --output "$WORK/gpu-probe"
python3 -I -B "$REPO/portable/xr1/run.py" convert --repo "$REPO" --image "$IMAGE" --data "$DATA" --binding "$WORK/binding" --output "$WORK/converted"
python3 -I -B "$REPO/portable/xr1/run.py" validate --repo "$REPO" --image "$IMAGE" --data "$DATA" --binding "$WORK/binding" --weights "$WORK/stage2" --tokenizer "$WORK/tokenizer" --output "$WORK/validated"
python3 -I -B "$REPO/portable/xr1/run.py" train --steps 50 --repo "$REPO" --image "$IMAGE" --data "$DATA" --binding "$WORK/binding" --weights "$WORK/stage2" --tokenizer "$WORK/tokenizer" --output "$WORK/trained"
python3 -I -B "$REPO/portable/xr1/run.py" reload --repo "$REPO" --image "$IMAGE" --data "$DATA" --binding "$WORK/binding" --weights "$WORK/stage2" --tokenizer "$WORK/tokenizer" --checkpoint "$WORK/trained/run/checkpoint-50" --output "$WORK/reloaded"
```

`recipes.json` defines both the 50-step 8-GPU diagnostic profile (global batch `8`) and the full `40,000`-step recipe (gradient accumulation `4`, global batch `32`, `bf16`, AdamW, ZeRO-2). For closed-loop `H01/01` Isaac Sim evaluation, see [`portable/xr1_h01/README.md`](../xr1_h01/README.md).
