# Psi0 Isolated GPU Container Environment

Builds an offline `Python 3.11.14` + `PyTorch 2.7.0` + `torchvision 0.22.0` + `Transformers 4.57.1` + `FlashAttention 2.7.4.post1` container image for `Psi0` config validation, data validation, and 8-GPU training without baking weights or datasets into the image.

## 1. Fetch Pinned Wheels & Build Offline Image

`requirements.lock` and `wheels-manifest.json` lock all 138 wheels (`3,821,717,348` bytes) by exact version, byte size, and SHA-256 (`wheel-origins.json`, `source-downloads.json`):

```bash
docker pull "$(cat portable/psi0/gpu/base-image.txt)"
/usr/bin/python3 -I -B portable/psi0/gpu/fetch_wheels.py   --output /srv/dojo-build/psi0-wheels
/usr/bin/python3 -I -B portable/psi0/gpu/build_image.py   --bundle /srv/dojo-build/psi0-wheels   --receipt /srv/dojo-build/psi0-image.json
```

Installation runs with `--network none --no-index --require-hashes` followed by `pip check`, recording the immutable `sha256:...` `image_id` in `psi0-image.json`.

## 2. Validation & 8-GPU Training Sequence

```bash
/usr/bin/python3 -I -B portable/psi0/run.py validate-config   --data "$VIEW" --weights "$FOUNDATION" --clip "$CLIP"   --image "$GPU_IMAGE" --output /srv/dojo-runs/psi0-config

/usr/bin/python3 -I -B portable/psi0/run.py validate-data   --data "$VIEW" --weights "$FOUNDATION" --clip "$CLIP"   --image "$GPU_IMAGE" --output /srv/dojo-runs/psi0-data

/usr/bin/python3 -I -B portable/psi0/run.py train   --data "$VIEW" --weights "$FOUNDATION" --clip "$CLIP"   --image "$GPU_IMAGE" --steps 50 --memory 128g --output /srv/dojo-runs/psi0-train
```

Single-node distributed training binds `127.0.0.1:29500` over `lo` inside `--network=none` containers (verified on `8 × NVIDIA A800-SXM4-80GB`, `128 GiB` RAM cap, `8 GiB` `/dev/shm`).

## 3. Optional Host Driver Snapshot (Without NVIDIA Container Toolkit)

On hosts lacking NVIDIA Container Toolkit, create a read-only SHA-256-verified userspace driver bundle matching the active kernel driver and pass `--driver-bundle "$NEW_DRIVER_BUNDLE"`:

```bash
python3 -I -B portable/psi0/gpu/snapshot_driver.py   --library-directory /usr/lib/x86_64-linux-gnu   --nvidia-smi /usr/bin/nvidia-smi   --output "$NEW_DRIVER_BUNDLE"
```
