# XR-1 H01 Scene/Controller Bootstrap and Historical Reproduction

This directory provides a self-contained single-episode reproduction entry for Apartment **`H01` (Lift a cardboard box / frozen initial-state slot `01`)** using the 40,000-step **`checkpoint-40000`**, canonical visual scene assets, and **NVIDIA Isaac Sim 5.1.0 PathTracing** rendering paired with **MuJoCo 3.3.1** physics (Isaac Sim runs rendering only; PhysX stepping is disabled). Each run executes one episode until task completion or the `180 s` scoring deadline, stops the policy and renderer workers cleanly, and records full `50 Hz` trajectory states and policy requests.

> Single-slot reproduction verifies end-to-end closed-loop execution on `H01/01`; GPU/RTX floating-point non-determinism can produce minor trajectory timing variations across hardware.

## 1. Host & Container Prerequisites

Verified on a single **NVIDIA RTX 4090** (`Linux x86_64`, NVIDIA Driver, Docker, and NVIDIA Container Toolkit). Keep repository, download, and workspace directories separate, replacing `/absolute/...` with explicit absolute host paths.

Build the isolated simulation and policy images from this directory:

```bash
docker build -f Dockerfile.sim -t humanoiddojo-xr1-h01-sim:741-v1 .
docker build -f Dockerfile.policy -t humanoiddojo-xr1-h01-policy:741-v1 .
```

Create a separate **Python 3.11** host environment for Isaac Sim 5.1.0 rendering (see [NVIDIA Isaac Sim 5.1 Python Installation](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html)):

```bash
python3.11 -m venv /absolute/isaac-env
/absolute/isaac-env/bin/python -m pip install --upgrade pip
/absolute/isaac-env/bin/python -m pip install 'isaacsim[all,extscache]==5.1.0.0' --extra-index-url https://pypi.nvidia.com
/absolute/isaac-env/bin/python -m pip install mujoco==3.3.1 numpy==1.26.0 pillow==11.3.0
```

Pass the virtualenv binary `/absolute/isaac-env/bin/python` directly (do not dereference symlinks to the system Python binary). The launcher sets `OMNI_KIT_ACCEPT_EULA=YES` when starting Isaac Sim.

## 2. Scene & Controller Asset Assembly

`release.json` pins exact revisions, byte sizes, and SHA-256 digests for the `xr1-h01-741-v1-assets.tar.gz` scene archive, the two official NVIDIA GEAR-SONIC ONNX controller files, and the expected `checkpoint-40000` files.

```bash
# Omit --token-file once the Hugging Face repository is public:
python3 -I -B fetch.py --output /absolute/downloads/xr1-h01
python3 -I -B install.py   --archive /absolute/downloads/xr1-h01/xr1-h01-741-v1-assets.tar.gz   --workspace /absolute/workspaces/xr1-h01
```

`--workspace` must be a fresh directory outside the Git checkout. `install.py` verifies all archive checksums, overlays Git-versioned runtime scripts and `config-template/` configurations, resolves relative OpenUSD references, and verifies the two GEAR-SONIC ONNX files downloaded directly from official [NVIDIA/GEAR-SONIC](https://huggingface.co/nvidia/GEAR-SONIC):

- [`model_decoder.onnx`](https://huggingface.co/nvidia/GEAR-SONIC/resolve/6733128a3d8a523b1418b06bca3cdf61c8b0987f/model_decoder.onnx) (`40.9 MB`, maps latent motion tokens + proprioception to 29 body joint targets)
- [`model_encoder.onnx`](https://huggingface.co/nvidia/GEAR-SONIC/resolve/6733128a3d8a523b1418b06bca3cdf61c8b0987f/model_encoder.onnx) (`50.1 MB`, generates motion encodings during the `2.0 s` standing settle phase)

## 3. Policy Checkpoint Layout

HumanoidDojo does not redistribute third-party pretrained or fine-tuned policy weights. Place an Apartment `H01–H10` (`50 Hz`) XR-1 checkpoint under the following layout. The unified launcher accepts compatible fine-tuned weights without the legacy pinned-checkpoint flag:

```text
/absolute/models/xr1-h01/
  data_features.json
  pretrained_model/
    config.json
    model.safetensors
```

For the reference `checkpoint-40000` recorded in `release.json`, `model.safetensors` is `8,283,537,508` bytes (`SHA-256: 156ebc648f7eab90ac0dc45d3b0e0a0a0f79fa0b7daf2c37a24069cff8b79d55`).

## 4. Run through the unified evaluation launcher

Use the [Unified Evaluation guide](../evaluation/README.md) for current Python launch commands, full40 scene preparation, fresh random starts, and custom model adapters. Run from the repository root after installing and configuring the resources in that guide:

```bash
python3 -I -B evaluate.py prepare --tasks H01
python3 -I -B evaluate.py run \
  --model-config "$DOJO_EVAL_HOME/my-model/model.json" \
  --checkpoint "$PROJECT/models/xr1-h01" --task H01 --episodes 1
```

Create the configuration first with the guide's `init-adapter --from-model XR1` command. Add `--preflight-only` to check a newly generated start without loading weights. The original `run.py` remains a historical frozen-state reproduction tool; its fixed start and historical artifact paths below do not describe randomized launcher runs.

## 5. Output Artifacts

`<workspace>/latest-run.json` points to the active run directory containing:

- `result.json` — functional status (`result.status`), initial-state verification, and worker exit codes
- `simulation/outcome.json` — unified `H01` physical stage-scoring verdict
- `simulation/trajectory/states.npz` & `scene.mjb` — lossless `50 Hz` MuJoCo trajectory for offline replay
- `simulation/trajectory/policy-requests.npz` — observations, actions, seeds, and timestamps
- `simulation/first-isaac-observation.png` — first rendered RGB frame fed to the policy
- `renderer.log`, `policy.log`, `simulation.log` — worker diagnostic logs

Reference verification on a single RTX 4090 (`validation.json`) completed `H01/01` with `SUCCESS` in `37.23 s` simulated scoring time (`0` initial `qpos`/`qvel` drift).

## 6. Offline MuJoCo Video Replay

`runtime-template/runtime/xr1-741/deployment/mujoco_replay.py` replays a recorded `scene.mjb` + `states.npz` trajectory via `mj_forward` (no physics stepping or policy inference required):

| Setting | Default Behavior |
| :--- | :--- |
| Near / Far Clip | Overrides GL camera frustum to **`0.01 m / 1000 m`** after each `update_scene`, preserving FOV and aspect ratio |
| Backface Culling | Disabled; shadows enabled (`4096` shadow map, `4×` MSAA) |
| Render Backend | Hardware NVIDIA `EGL` (`GL_VENDOR` verified; Mesa/`llvmpipe` software fallback rejected) |
| Viewports | `640×480` single view; `1280×480` side-by-side external + ego view |
| Frame Rate & Codec | `20 fps` nearest-state sampling (retaining terminal state) → H.264 MP4 (`--video`) or raw RGB24 stream |

Host execution (with `mujoco==3.3.1`, `numpy`, `pillow`, `PyOpenGL`, and `ffmpeg`):

```bash
/absolute/replay-env/bin/python -I -B   runtime-template/runtime/xr1-741/deployment/mujoco_replay.py   --input /absolute/workspaces/xr1-h01/runs/RUN_ID/simulation/trajectory   --output /absolute/replay-output --video
```

Containerized execution using NVIDIA Container Toolkit (`compute,utility,graphics`):

```bash
mkdir -p /absolute/replay-output
docker run --rm --gpus all   -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics   -e MUJOCO_GL=egl -e PYOPENGL_PLATFORM=egl   --mount type=bind,src=/absolute/workspaces/xr1-h01/runs/RUN_ID,dst=/input,readonly   --mount type=bind,src=/absolute/replay-output,dst=/output   --mount type=bind,src=/absolute/HumanoidDojo-Benchmark/portable/xr1_h01/runtime-template/runtime/xr1-741/deployment/mujoco_replay.py,dst=/replay.py,readonly   humanoiddojo-xr1-h01-sim:741-v1 python -I -B /replay.py --video
```

CPU-only replay contract test: `/absolute/replay-env/bin/python -I -B test_mujoco_replay.py` (see [`replay-validation.json`](replay-validation.json)).
