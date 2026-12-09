# Ψ0 (Psi0) Isolated Conversion and Training Entrypoint

This module constructs isolated `Psi0` training views from `HumanoidDojo-Main` (`30 Hz` LeRobot v2.1) trajectories and dispatches containerized config/data validation and 8-GPU training without modifying raw datasets or redistributing weights.

- **Quickest CPU Start (No GPU or Weights Required)**: Follow [`docs/PSI0-QUICKSTART.md`](../../docs/PSI0-QUICKSTART.md) (`portable/psi0/cpu/`).
- **Source & Wheelhouse Preparation**: Follow [`docs/TRAINING-PREPARATION.md`](../../docs/TRAINING-PREPARATION.md).
- **Diagnostic End-to-End Walkthrough**: See [`M3.md`](M3.md) and [`REFERENCE.md`](REFERENCE.md).

## 1. CPU Container Setup

```bash
git lfs pull
docker pull "$(cat benchmark/runtime/image.txt)"
```

All commands run with `python3 -I -B` inside `--network=none` containers with read-only mounts for code, data, and weights.

## 2. Building an Isolated Psi0 Data View

Pass a task's `30hz` directory (retaining the `Humanoid-Main ` directory name or its percent-encoded download layout) and a fresh output path outside the repository and dataset tree:

```bash
SOURCE='/srv/downloads/humanoiddojo/Humanoid-Main /Apartment/H01/30hz'
OUTPUT='/srv/dojo-derived/psi0-h01-episode0'
/usr/bin/python3 -I -B portable/psi0/run.py convert   --data "$SOURCE" --output "$OUTPUT"   --task-id H01 --numbering-version user-reordered-20261128-v2   --episodes 0
```

| Modality | Raw Dataset (v1.0) | Derived Psi0 View (`$OUTPUT/view`) | Model Tensor |
| :--- | :--- | :--- | :--- |
| Proprioception | `46`-D (`float32`) | `43`-D ordered joints (gravity 3-D excluded) | Padded to `45`-D |
| Action | `78`-D (`64` SONIC + `14` hand) | `64` motion tokens + `14` named hand targets | Padded to `80`-D (horizon `30`) |
| Video | `observation.images.ego_view` | Byte-identical copy under `observation.images.egocentric` | Frozen VLM transforms |

## 3. Weight Preflight & 8-GPU Training

Download and verify upstream `Psi0` foundation weights and `CLIP` (`openai/clip-vit-large-patch14`) via [`weights/README.md`](weights/README.md), and build the offline GPU image via [`gpu/README.md`](gpu/README.md):

```bash
FOUNDATION='/srv/downloads/psi0-foundation'
CLIP='/srv/downloads/clip-vit-large-patch14'

/usr/bin/python3 -I -B portable/psi0/run.py plan   --data "$OUTPUT/view" --weights "$FOUNDATION" --clip "$CLIP"   --output /srv/dojo-derived/psi0-plan

/usr/bin/python3 -I -B portable/psi0/run.py validate-config   --data "$OUTPUT/view" --weights "$FOUNDATION" --clip "$CLIP"   --image "$GPU_IMAGE" --output /srv/dojo-derived/psi0-config

/usr/bin/python3 -I -B portable/psi0/run.py validate-data   --data "$OUTPUT/view" --weights "$FOUNDATION" --clip "$CLIP"   --image "$GPU_IMAGE" --output /srv/dojo-derived/psi0-data-check

/usr/bin/python3 -I -B portable/psi0/run.py train   --data "$OUTPUT/view" --weights "$FOUNDATION" --clip "$CLIP"   --image "$GPU_IMAGE" --steps 50 --memory 128g --output /srv/dojo-derived/psi0-short-train
```

Standard benchmark fine-tuning uses seed `292285`, 8 GPUs, per-GPU batch `16` (global batch `128`), LR `1e-4`, action horizon `30`, and `40,000` steps. Run contract unit tests via `/usr/bin/python3 -I -B portable/psi0/run.py test --output /srv/dojo-derived/psi0-contract-tests`.
