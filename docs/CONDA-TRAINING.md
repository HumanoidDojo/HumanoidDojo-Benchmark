# Conda training

Six independent Conda environments replace the Docker training interfaces. Commands below run from the repository root and use `python`. The installer selects the required Python and CUDA toolkit for each model; do not install all six models into one environment.

## What was validated

| Model | Python | PyTorch / CUDA | GPUs | Optimizer updates | Result |
|---|---|---|---:|---:|---|
| XR1 | 3.11.18 | 2.7.0 / 12.6 | 8 | 2 | Passed |
| Psi0 | 3.11.18 | 2.7.0 / 12.6 | 8 | 2 | Passed |
| pi05 | 3.11.18 | 2.7.1 / 12.6; JAX 0.5.3 | 8 | 2 | Passed |
| FastWAM | 3.11.18 | 2.7.1 / 12.8 | 8 | 2 | Passed |
| GR00T | 3.12.16 | 2.9.0 / 12.8 | 1 | 2 | Passed |
| XiaomiXR1 | 3.11.18 | 2.8.0 / 12.8 | 8 | 2 | Passed |

These runs used A800-SXM4-80GB GPUs and the complete H10 training view (50 demonstrations; 30 Hz for Psi0, 50 Hz for the others). Each short run sampled only enough batches for two updates. Parameter changes, saved checkpoints and successful process exits were checked. See the [acceptance record](../validation/conda-training/smoke-20261210.json).

This is **short-run training acceptance**, not convergence, checkpoint-reload, resume or benchmark-success acceptance. The published H10 adapter accepts 1–50 updates and does not resume existing runs. Historical 40,000-step recipes remain reference material, not a newly validated full-training promise. StarVLA and OpenWAM are outside this interface.

The accepted environments were assembled from existing Conda prefixes and verified dependency artifacts. The new clean-machine installer below has CPU contract tests, but its complete download/build sequence has **not** been rerun on a blank machine. Do not confuse an observed package snapshot with a verified fresh installation.

## 1. Install an environment

Prerequisites: Linux x86-64, Miniconda or Anaconda on `PATH`, a compatible NVIDIA driver, Git, FFmpeg, and C/C++ build tools. Conda installs a model-specific CUDA toolkit; it does not install or upgrade the system driver.

```bash
cd HumanoidDojo-Benchmark
export PROJECT="$PWD"
python tools/setup_training.py XR1
conda activate "$PROJECT/envs/h10-xr1"
```

To install all six environments sequentially:

```bash
python tools/setup_training.py all
```

| Model argument | Environment directory |
|---|---|
| `XR1` | `envs/h10-xr1` |
| `Psi0` | `envs/h10-psi0` |
| `pi05` | `envs/h10-pi05` |
| `FastWAM` | `envs/h10-fastwam` |
| `GR00T` | `envs/h10-gr00t` |
| `XiaomiXR1` | `envs/h10-xiaomixr1` |

The installer creates a new prefix, installs pinned dependencies in build order, applies the accepted XR1/pi05 DeepSpeed patch, checks package versions and `pip check`, and builds Xiaomi's FusedAdam using that environment's Torch/CUDA ABI. Flash Attention builds can take time. No model training or weight download starts during installation.

Existing environments are not overwritten. `--resume` only continues a prefix created by this installer. Use `--project /absolute/path/to/another-project` for a separate installation. Preview all commands without changing anything:

```bash
python tools/setup_training.py all --dry-run
```

For an available matching wheelhouse and cached Conda packages, use `--offline --wheelhouse /absolute/path/to/wheels`. To copy a validated prefix, use `--clone-from /absolute/path/to/validated-env`; compiled extensions still need a matching toolkit (`--cuda-home /absolute/path/to/cuda` if it is outside the prefix). Do not reuse extensions built against a different PyTorch/CUDA ABI.

The [environment profiles](../environments/conda/profiles.json) and per-model `requirements.txt` are the effective pins. XR1/pi05 exports contained duplicate `packaging` and `setuptools` metadata; the installable pins use the actually imported versions, 26.3 and 84.2.1. `observed-conda-packages.json` preserves the Conda-side observation. Extra inherited packages and Python patch versions mean these are not byte-identical copies of historical images.

## 2. Download data and provide model inputs

```bash
python -I -B tools/dataset.py download --bundle full --output "$PROJECT/data"
python -I -B tools/dataset.py verify --bundle full --output "$PROJECT/data"
```

If HF access requires authentication, add `--token-file /absolute/private/hf-token` to the download command. Keep credentials outside Git. The downloader verifies pinned sizes and SHA256 hashes. Training reads:

```text
data/dataset/Humanoid-Main%20/Apartment/H10/30hz/  # Psi0
data/dataset/Humanoid-Main%20/Apartment/H10/50hz/  # Other five models
```

`Humanoid-Main%20` is the literal directory name, including `%20`. Training creates writable model-specific views under `runs/`; the downloaded data stays unchanged.

For XR1, download the pinned official Stage2 model and tokenizer:

```bash
python portable/xr1/fetch_inputs.py --repo "$PROJECT" --bundle stage2 \
  --output "$PROJECT/models/xr1/stage2" \
  --receipt "$PROJECT/models/xr1/stage2-receipt.json"
python portable/xr1/fetch_inputs.py --repo "$PROJECT" --bundle tokenizer \
  --output "$PROJECT/models/xr1/tokenizer" \
  --receipt "$PROJECT/models/xr1/tokenizer-receipt.json"
```

For Psi0, the pinned acquisition helper downloads both required snapshots:

```bash
python -I -B portable/psi0/weights/manage.py download --output "$PROJECT/models/psi0"
```

Provide the following existing resources for other models, or change the `resources` paths in the corresponding [JSON configuration](../configs/conda-h10/). Model weights are not included in Git or the scene packages.

| Model | Paths relative to `$PROJECT` | Input contract |
|---|---|---|
| XR1 | `models/xr1/stage2`, `models/xr1/tokenizer` | Pinned [XR-1-Stage2](https://modelscope.cn/models/X-Humanoid/XR-1-Stage2) and tokenizer; commands above |
| Psi0 | `models/psi0/foundation`, `models/psi0/clip` | [Pinned foundation and CLIP acquisition](../portable/psi0/weights/README.md) |
| pi05 | `models/pi05/params`, `models/pi05/tokenizer` | OpenPI `pi05_base/params` and `paligemma_tokenizer.model`; [pinned weight manifest](../portable/pi05/weights-files.json), [tokenizer manifest](../portable/pi05/tokenizer-files.json) |
| FastWAM | `models/fastwam/foundation`, `models/fastwam/action-weights` | Wan2.2 TI2V 5B foundation including T5/tokenizer, plus `ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt`; [source guide](../portable/native/sources/fastwam-source/README.md) |
| GR00T | `models/gr00t/weights`, `models/gr00t/Cosmos-Reason2-2B` | [GR00T-N1.7-3B](https://huggingface.co/nvidia/GR00T-N1.7-3B), [Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B); obtain upstream access first |
| XiaomiXR1 | `models/xiaomi/weights`, `models/xiaomi/Qwen3-VL-4B-Instruct` | Adapted `model_states_sonic80.pt` and Qwen tokenizer/config. The unmodified official base checkpoint is **not** a drop-in SONIC-80 checkpoint. |

Xiaomi also uses `envs/h10-xiaomixr1/native-extensions/fused_adam`, built by the installer. Existing users may explicitly bind an already validated ABI-compatible extension in their JSON config.

## 3. Start a short training run

```bash
conda activate "$PROJECT/envs/h10-xr1"
python tools/train.py XR1 --gpus 0,1,2,3,4,5,6,7 --steps 2
```

Each call creates a unique output directory under `runs/`. The launcher selects the model's Conda Python explicitly; activating it is convenient but does not make a different model use the wrong environment.

```bash
python tools/train.py Psi0      --gpus 0,1,2,3,4,5,6,7 --steps 2
python tools/train.py pi05      --gpus 0,1,2,3,4,5,6,7 --steps 2
python tools/train.py FastWAM   --gpus 0,1,2,3,4,5,6,7 --steps 2
python tools/train.py GR00T     --gpus 0                 --steps 2
python tools/train.py XiaomiXR1 --gpus 0,1,2,3,4,5,6,7 --steps 2
```

Run these sequentially when they share GPUs. The launcher refuses occupied GPUs. FastWAM and Xiaomi's tested configuration ran out of memory on one 80 GB GPU, so use the accepted eight-GPU configuration as the starting point.

To change batch size, gradient accumulation, learning rate, seed or checkpoint frequency, copy a file from `configs/conda-h10/`, edit it, and pass `--config /absolute/path/to/config.json`. Global batch is calculated as `GPU count × per_device_batch × gradient_accumulation_steps`. pi05 uses a sharded batch and requires accumulation of 1. Task mappings and action horizons are checked, not silently adjusted.

Additional options:

```bash
python tools/train.py XR1 --dry-run
python tools/train.py XR1 --check-env
python tools/train.py XR1 --prepare-data
python tools/train.py XR1 --output "$PROJECT/runs/xr1-example" --steps 2
```

`--dry-run` prints the selected paths/configuration without loading a model; the supplied data/resources must exist. `--check-env` performs imports and tiny GPU operations. `--prepare-data` also verifies data and builds the model view, without model training. An explicit output directory must be new and disjoint from data and weights.

## pi05 driver compatibility

On the validation server, system driver 550.127.05 produced a JAX compilation SIGSEGV even for a small matrix-gradient test. Prioritizing the existing CUDA compatibility library (`libcuda.so.580.126.20`) fixed both that test and the eight-GPU training smoke. No JAX upgrade, system driver change or disabled autotuning was used in the accepted run.

On a host that needs an existing compatible library directory, select it explicitly:

```bash
python tools/train.py pi05 --steps 2 --gpus 0,1,2,3,4,5,6,7 \
  --cuda-compat-lib /absolute/path/to/cuda/compat
```

The directory must contain `libcuda.so.1`. It is added only to this run's library path. Do not copy the validation server's absolute path blindly; compatibility depends on the target GPU and driver. The pi05 environment probe now compiles a small gradient rather than only enumerating devices.

## Results and limitations

Inspect `launch.json`, `environment.json`, `train-config.json`, `exit.json`, `training.json`, `optimizer-audit*.json`, and `train.log` in the output directory. `training.json` points to the checkpoint. Psi0 fine-tunes the action header; the model-specific adapters preserve their native training scope.

XR1 recorded two optimizer calls on all eight ranks; six ranks had a changed nonzero-gradient sample, while two had no nonzero gradient in the sampled first 4096 elements. This is a sampling limitation, not proof that every rank's sample changed. The global step and checkpoint were independently confirmed. Xiaomi's accepted seed environment retained a Decord wheel platform-metadata warning despite a successful training run; a new installation must pass its own dependency checks.

Container training entrypoints/build files have been removed. Legacy inference/probe wrappers, simulation containers, upstream source archives and historical acceptance evidence are separate. Old checkpoint receipts can be tied to an earlier Git revision; they are not evidence that the new Conda checkpoints have passed reload validation.
