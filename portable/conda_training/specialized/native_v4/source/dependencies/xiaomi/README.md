# Post-Training & Deployment

Post-training and deployment code for **Xiaomi-Robotics-1** — fine-tune the released checkpoint on your own data and deploy the model with the same client–server runtime used for evaluation.

All commands below run from the `xr1/` directory.

---

## Installation

Requires Python ≥ 3.9 and a CUDA GPU. `transformers` must be exactly `4.57.1` (other versions are unverified).

```bash
cd xr1
pip install -e .                 # installs assets/requirements.txt
pip install flash-attn --no-build-isolation
```

`Qwen/Qwen3-VL-4B-Instruct` must be available from Hugging Face or the local cache (the VLM backbone used by the model).

---

## Checkpoint

Download the **[Xiaomi-Robotics-1-5B model](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-1-5B)** checkpoint from Hugging Face and save it as `pretrained_ckpt/model_states.pt`.

---

## Data

Download the **[XR-1 post-training demo dataset](https://huggingface.co/datasets/XiaomiRobotics/xr1_post_train_demo/tree/main)** from Hugging Face. Each episode is one metadata JSON plus three synchronized videos (ego / wrist-left / wrist-right). See [`docs/data_format.md`](docs/data_format.md) for the full JSON schema.

The default config (`configs/data/load_washer.yaml`) expects five example episodes at `data/json1.json` … `data/json5.json`, with their videos under `data/videos/`. To train on your own data, edit that config:

1. Set `paths` to JSON files or directories (directories are scanned recursively).
2. Replace `mean` and `std` with the per-step mean and standard deviation of the packed relative actions. Both arrays must have shape `(action_length, action_dim)`; the defaults are `action_length = 30` and `action_dim = 60`.
3. Replace `q01` / `q99` with quantiles of the packed robot states. Both arrays must have shape `(state_length, state_dim)`; the defaults are `state_length = 1` and `state_dim = 60`.

Video paths are read from each JSON file. `crop_bbox` uses `(top, left, height, width)` and may be `null`.

---

## Training

Log in to Weights & Biases, then launch training via the launcher script:

```bash
wandb login

RESOURCE_GPU=1 bash scripts/train.sh \
  trainer.project="xiaomi-robotics-1" \
  trainer.exp_name="posttrain" \
  trainer.default_root_dir="outputs" \
  data=load_washer \
  model=posttrain \
  model.params.pretrained="pretrained_ckpt/model_states.pt"
```

`RESOURCE_GPU` is the number of local GPUs. For multi-node, the launcher also reads `WORLD_SIZE`, `RANK`, `MASTER_ADDR`, and `MASTER_PORT` directly. Asynchronous training is enabled by default; add `model.params.model.async_train=false` for synchronous training.

Checkpoints and the resolved config are written to `outputs/project_<project>/<exp_name>/` (e.g. `outputs/project_xiaomi-robotics-1/posttrain/`).

---

## Deployment

Serve a trained checkpoint with the inference server (requires `tmux`):

```bash
bash scripts/deploy.sh outputs/project_xiaomi-robotics-1/posttrain 1 1
```

The last two arguments are `<num_ports> <num_gpus>`; ports start at `10086`. Inspect the servers with `tmux attach -t model_servers`.

### Client API

`mibot/server/runtime/client.py` accepts three PIL images, an instruction, and the current robot state, and returns `raw_action`, `action_components`, and `action_targets`.

The robot state contains `left/right_arm_joint`, `left/right_gripper_pos`, `left/right_ee_pos`, and `left/right_ee_rotm` (`waist_pos` is optional). For asynchronous execution, pass an `(N, 60)` unnormalized action prefix via `action_prefix=...`; optional camera crops are three `(top, left, height, width)` tuples via `crop_bboxes=...`.

---

## License

Licensed under the [Apache License 2.0](../LICENSE).


## G1 + Wuji v1 (state72 / action104)

This local extension is based on LocoManiLab's Xiaomi-Robotics-1 fork at
`8598deffcc560c4ca8aad616c82f925b248de8c1`. Select `layout: wuji20` in
`data.params.train_datasets` and `model=posttrain_wuji20`. The existing `sonic7`
layout remains available and is the default for old configs.

- State: left leg6, right leg6, waist3, left arm7, right arm7, left hand20,
  right hand20, projected gravity3. Exactly 72 values, no padding.
- Action: absolute SONIC latent64, absolute left Wuji20, absolute right Wuji20.
  Exactly 104 values. Hand units are radians, finger1..5 / joint1..4 order.
- Keep the current S02 dataset's 50 Hz. The new model config keeps the existing
  30-step chunk (0.6 seconds at 50 Hz). This change does not extend the existing
  60 action-time token limit and does not add tactile inputs.
- `SonicJsonDataset` and `deploy/run_xr1_server.py` use the same layout and saved
  normalization. Serving accepts raw `q` with 72 values or the eight named state
  groups, including `projected_gravity`. An explicit action prefix must have
  exactly 104 columns; legacy 78/80-wide prefixes are rejected.

Run these commands from `xr1/` in the separately provisioned **Xiaomi XR1** model
Python environment (Transformers 4.57.1 and the upstream native dependencies).
The Beijing Open-X-Humanoid XR-1 environment is not a substitute.

```bash
python scripts/data/wuji_sonic_to_xr1_json.py \
  --data-root /path/to/S02_lerobot \
  --out-dir /path/to/xr1_wuji/S02 --verify-frames
python scripts/data/compute_xr1_stats.py \
  --json-dir /path/to/xr1_wuji/S02 --layout wuji20 \
  --name s02_wuji20 --action-length 30 --batch-size 4
python scripts/data/verify_wuji_conversion.py \
  --source /path/to/S02_lerobot --converted /path/to/xr1_wuji/S02 \
  --config configs/data/s02_wuji20.yaml --report /path/to/verification.json
```

The converter uses `modality.json` field slices, checks the Wuji joint order and
unit gravity, preserves absolute actions, and verifies video frame count/fps when
requested. It refuses an existing output directory. Provenance uses a `.report`
extension so the recursive JSON episode loader cannot mistake it for an episode.
Statistics are computed from the supplied training episodes only. For validation
or held-out evaluation, split episodes before computing statistics; the supplied
S02 conversion preserves its existing all-50 training membership. Wuji statistics
exclude invalid episode-tail padding. Save the generated config with the weights.

Prepare a separate initialization checkpoint (this does not resume training):

```bash
python tools/adapt_wuji_checkpoint.py \
  --input /path/to/xiaomi/model_states.pt \
  --output /path/to/xiaomi/model_states_wuji104.pt --source-layout upstream60
# For an existing Xiaomi SONIC80 checkpoint, use --source-layout sonic80 instead.
```

Both state projectors and all three action-facing projectors are adapted. For the
original upstream60 space, these five interface tensors are initialized with the
upstream normal initialization because EE deltas are not SONIC coordinates. For
sonic80, only the 64 latent action coordinates and the 29 named body coordinates
are copied; both old hands and padding are discarded, and new hand/gravity weights
start at zero. The right-arm state coordinates move from 29:36 to 22:29. Candidate
weights are handled per choice, not by copying their first contiguous rows.
The remaining tensors are preserved. SONIC transfer requires matching encoder
semantics and normalization; different normalization requires explicit remapping
or fresh interface initialization. The output retains only `module` weights;
optimizer/scheduler/RNG metadata is intentionally not reused after shape changes.
The checkpoint must be an XR1 `.pt` dictionary containing `module` tensors.

After dependencies, the real checkpoint and Qwen cache are available, the native
training entry is:

```bash
RESOURCE_GPU=8 bash scripts/train.sh \
  data=s02_wuji20 model=posttrain_wuji20 \
  model.params.pretrained=/path/to/xiaomi/model_states_wuji104.pt \
  trainer.project=wuji20 trainer.exp_name=s02
```

The above command starts training; data preparation and CPU tests do not. The
frequency-loss settings are inherited from the SONIC recipe, not tuned for Wuji.
Use the compatibility server with the resulting run directory for inference:
`python ../deploy/run_xr1_server.py --run-dir /path/to/run --initial-prompt 'task'`.
A base or widened checkpoint alone is not a trained Wuji policy.

CPU tests from the repository root:
`python -m pytest -q tests/test_wuji20.py tests/test_locomanilab_entrypoints.py`.
Projection tests execute the actual XR1 projector declarations without allocating
its VLM/DiT; serving tests substitute the tokenizer and neural generator. These
checks establish tensor/data contracts, not full-model GPU or closed-loop success.
