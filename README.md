<div align="center">

<img src="https://humanoiddojo.github.io/assets/logo-light.png" alt="HumanoidDojo" width="320"></img>

<h2 align="center">HumanoidDojo: A Comprehensive Humanoid Loco-Manipulation Benchmark for Whole-Body Coordination and Long-Horizon Tasks</h2>

<p align="center">
  <a href="https://humanoiddojo.github.io/"><img src="https://img.shields.io/badge/Website-HumanoidDojo-2D5FD9?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Website" height="28"/></a>
  <a href="https://arxiv.org/abs/2612.11989"><img src="https://img.shields.io/badge/arXiv-2612.11989-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv" height="28"/></a>
  <a href="https://humanoiddojo.github.io/docs/"><img src="https://img.shields.io/badge/Docs-User_Guide-0F766E?style=for-the-badge&logo=readthedocs&logoColor=white" alt="Docs" height="28"/></a>
  <a href="https://github.com/HumanoidDojo/HumanoidDojo-Benchmark"><img src="https://img.shields.io/badge/GitHub-Code-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub" height="28"/></a>
  <a href="https://huggingface.co/datasets/HumanoidLab/"><img src="https://img.shields.io/badge/Hugging_Face-HumanoidLab-FFD21E?style=for-the-badge&logo=huggingface&logoColor=FFD21E" alt="Hugging Face" height="28"/></a>
  <a href="https://humanoiddojo.github.io/leaderboard/"><img src="https://img.shields.io/badge/Leaderboard-Rankings-7C3AED?style=for-the-badge&logo=googlescholar&logoColor=white" alt="Leaderboard" height="28"/></a>
</p>

</div>

## 📣 News

- **December 10, 2026** — Added unified randomized evaluation with six model adapters, an open `--model-config` interface, and corrected FastWAM hand action ordering. [Evaluation guide](portable/evaluation/README.md).
- **December 10, 2026** — Published six validated Conda training configurations and a unified Python launcher; removed Docker training entrypoints. [Setup and validation scope](docs/CONDA-TRAINING.md).
- **December 7, 2026** — Split the four scene bundles into HF-hosted **v1.0 asset archives** and [Git-managed runtime code](docs/SCENE-ASSET-INSTALLATION.md). Algorithms can now be updated without republishing scene assets; previous mixed archives remain available at fixed historical revisions.
- **December 7, 2026** — Released the official **HumanoidDojo** benchmark repository (`HumanoidDojo/HumanoidDojo-Benchmark`), official scene archives (`scenes/v1.0/` on [Hugging Face](https://huggingface.co/datasets/HumanoidLab/HumanoidDojo-Scenes)), and the verified **XR-1 H01/01** Isaac Sim PathTracing reproduction pipeline (`portable/xr1_h01/`).
- **December 2026** — Released the HumanoidDojo paper ([arXiv:2612.11989](https://arxiv.org/abs/2612.11989)), [project webpage](https://humanoiddojo.github.io/), and [official leaderboard](https://humanoiddojo.github.io/leaderboard/).

## ✨ Highlights

<p align="center">
  <img src="https://humanoiddojo.github.io/assets/overview-figure1.jpg?v=20261208d" width="85%" alt="Overview of HumanoidDojo"></img>
</p>

<p align="center"><em>Overview of HumanoidDojo — 56 Tasks · 164 Verifiable Stages · 2,800 Demonstrations · 6 Environments.</em></p>

- 🤖 **Comprehensive humanoid loco-manipulation benchmark** — 56 tasks across 6 real-world-inspired environments (Home, Office, Retail, Industry, dexterous-hand tactile convenience store, and physical Unitree G1 real-world suites) with 164 verifiable stages and 2,800 demonstrations (50 episodes/task).
- 🧭 **Whole-body coordination & long-horizon evaluation** — evaluates coupled loco-manipulation, multi-stage sequential execution, and whole-body stability beyond tabletop manipulation.
- 🖐️ **Dexterous-hand & tactile sensing suites** — includes specialized dexterous manipulation protocols with `3×11` Dex3-1 and `24×32` Wuji Hand contact-depth tactile maps (`TacMaps`).
- 🎥 **Unified closed-loop evaluation** — select checkpoints and tasks with [`evaluate.py`](evaluate.py), fresh randomized starts, Isaac Sim PathTracing observations, MuJoCo physics, and official NVIDIA GEAR-SONIC controllers. Built-in and custom adapters use the same evaluation interface.
- 🧠 **Unified multi-model baseline recipes** — provides six Conda training adapters plus inference entries and method archives for 8 generalist policies (`π0.5`, `GR00T`, `Psi0`, `XR-1`, `FastWAM`, `Xiaomi-Robotics-1`, `StarVLA`, `OpenWAM`), with per-model status tracked in [`resources/model-status.json`](resources/model-status.json).
- 🛡️ **Zero-dependency verification CLI** — lightweight Python 3.10+ CLI (`humanoiddojo`) for environment diagnostics, Dataset (v1.0) manifest inspection, SHA-256-verified scene downloads, and isolated training/inference dispatch.

## 📊 Benchmark Suites

| Suite | Tasks | Verifiable Stages | Demos | Robot & Sensors | Description |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **HumanoidDojo-Main** | 40 | 129 | 2,000 | Unitree G1 + Dex3-1 | 4 core environments: Apartment (Home), Office, Retail, and Factory (Industry) |
| **HumanoidDojo-Dex** | 4 | 12 | 200 | Unitree G1 + 20-DoF Wuji Hand v1 | Dexterous five-finger manipulation in the Convenience Store scene |
| **HumanoidDojo-Tac** | 8 | 23 | 400 | Unitree G1 + Dex3-1 (`3×11`) & Wuji (`24×32` TacMaps) | Contact-depth tactile manipulation suite |
| **HumanoidDojo-Real** | 4 | Binary SR | 200 | Physical Unitree G1 + ZED Mini + SONIC WBC | Real-world evaluation across 4 physical tasks |

## 🚀 Quick Start

### 1. Clone the repository and define the three directories

```bash
git clone https://github.com/HumanoidDojo/HumanoidDojo-Benchmark.git
cd HumanoidDojo-Benchmark
export PROJECT="$PWD"
export DOJO_EVAL_HOME="$HOME/humanoiddojo-evaluation"
export DOJO_DATA_HOME="$PROJECT/data"
```

Run subsequent commands from the repository root. `PROJECT` contains the code, `DOJO_DATA_HOME` contains existing or downloaded data, and `DOJO_EVAL_HOME` contains scenes and shared runtime resources. Set these variables again in a new terminal. Replace example paths such as `/absolute/path/...` with real paths.

Keep the code and Conda environments in paths without spaces to avoid incorrect argument splitting in some native-extension compilers.

The Git repository does not contain large weights, demonstration data, or Conda environments. The frozen data inventory totals 20,251,307,179 bytes; downloaded model views, weights, environments, and training outputs require additional storage.

Reserve additional storage for every training checkpoint. Snapshots containing optimizer state can occupy tens of GiB. The original native-v4 launchers generally require at least 500 GiB free; this is only a startup threshold, and total training storage also depends on how many checkpoints are saved.

### 2. Install only the policies you need

Start with XR1:

```bash
python3 tools/setup_training.py XR1
conda activate "$PROJECT/envs/xr1"
python --version
```

The first installation downloads dependencies and compiles extensions; duration depends on network and CPU performance. Successful installation prints `Installed XR1`. Retain an existing environment; add `--resume` if this installer created it but installation did not finish.

For other methods, run the corresponding command below. Each method has its own environment:

| Method | Installation command | Environment path |
|---|---|---|
| XR1 | `python3 tools/setup_training.py XR1` | `envs/xr1` |
| Psi0 | `python3 tools/setup_training.py Psi0` | `envs/psi0` |
| π0.5 | `python3 tools/setup_training.py pi05` | `envs/pi05` |
| GR00T | `python3 tools/setup_training.py GR00T` | `envs/gr00t` |
| FastWAM | `python3 tools/setup_training.py FastWAM` | `envs/fastwam` |
| XiaomiXR1 | `python3 tools/setup_training.py XiaomiXR1` | `envs/xiaomixr1` |

For an environment installed elsewhere, add `--env-prefix /absolute/path/to/environment` to training commands. Use `--dry-run` to preview installation commands; a preview is not installation acceptance.

### 3. Connect prepared data

**Use existing 30 Hz / 50 Hz data directly, without resampling or changing the training/validation split.** Main Psi0 uses the existing 30 Hz view; the other five methods use 50 Hz views.

If data is not available locally, download the frozen full dataset:

```bash
python3 -I -B tools/dataset.py download --bundle full --output "$DOJO_DATA_HOME"
python3 -I -B tools/dataset.py verify --bundle full --output "$DOJO_DATA_HOME"
```

For HTTP 401/403 errors, first confirm that your Hugging Face account can access the [dataset repository](https://huggingface.co/datasets/HumanoidLab/HumanoidDojo), then append `--token-file /private/path/hf-token` to the download command. Keep the token file outside the checkout; the downloader does not write it into data or reports. Public resources do not require this argument.

Example downloaded paths:

```text
data/dataset/Humanoid-Main%20/Apartment/H10/30hz/
data/dataset/Humanoid-Main%20/Apartment/H10/50hz/
```

`%20` is part of the actual directory name. The `h01-episode0` download is an incomplete example and cannot replace the training dataset.

Data stored elsewhere does not need to be copied into the checkout. Add its path directly to the training command:

```bash
--data "/path/to/data/Apartment/H10/50hz"
```

The data root must contain `meta/info.json`, episode parquet files, and corresponding videos. Official manifest hashes are checked by default. For your own data following the same contract, use `--data-verification structure`; the report explicitly records structural verification only. This option does not make incompatible state, action, tactile, or task fields acceptable.

### 4. Prepare initial model weights

First download the two pinned XR1 inputs:

```bash
python portable/xr1/fetch_inputs.py --repo "$PROJECT" --bundle stage2 \
  --output "$PROJECT/models/xr1/stage2" \
  --receipt "$PROJECT/models/xr1/stage2-receipt.json"
python portable/xr1/fetch_inputs.py --repo "$PROJECT" --bundle tokenizer \
  --output "$PROJECT/models/xr1/tokenizer" \
  --receipt "$PROJECT/models/xr1/tokenizer-receipt.json"
```

Psi0 and π0.5 also provide pinned download entry points:

```bash
python -I -B portable/psi0/weights/manage.py download --output "$PROJECT/models/psi0"
python portable/pi05/fetch_inputs.py --repo "$PROJECT" --bundle weights \
  --output "$PROJECT/models/pi05/params" --receipt "$PROJECT/models/pi05/params-receipt.json"
python portable/pi05/fetch_inputs.py --repo "$PROJECT" --bundle tokenizer \
  --output "$PROJECT/models/pi05/tokenizer" --receipt "$PROJECT/models/pi05/tokenizer-receipt.json"
```

Pinned GR00T weights and the original Cosmos backbone have download entry points. Request access on the [Cosmos model page](https://huggingface.co/nvidia/Cosmos-Reason2-2B) using your own account. When authentication is required, save an [HF access token](https://huggingface.co/docs/hub/security-tokens) with read access in a private file outside the checkout, then append `--token-file /private/path/hf-token`. Omit authentication arguments for public files.

```bash
python3 tools/fetch_model_inputs.py download gr00t \
  --output "$PROJECT/models/gr00t/weights" \
  --receipt "$PROJECT/models/gr00t/weights-receipt.json"
python3 tools/fetch_model_inputs.py download cosmos \
  --output "$PROJECT/models/gr00t/Cosmos-Reason2-2B" \
  --hub-cache "$PROJECT/models/hub" \
  --receipt "$PROJECT/models/gr00t/cosmos-receipt.json" \
  --token-file /private/path/hf-token
```

These commands check the pinned revision, file sizes, and SHA values. `--hub-cache` also creates the original native-v4 offline cache layout for later use with `--resource hub="$PROJECT/models/hub"`. Downloads do not execute model code or use a GPU. To check existing resources, replace `download` with `verify` and choose a new receipt path.

For FastWAM and XiaomiXR1, follow the [initial weights guide](docs/MODEL-INPUTS.md) to download the pinned Wan/Xiaomi base/Qwen inputs and invoke the original converters to produce ActionDiT or SONIC80. The guide includes copyable download and conversion commands; private converted files from the old training server are not prerequisites. FastWAM conversion uses one free GPU; Xiaomi conversion uses the CPU. Neither starts training.

Reuse weights of the same version by binding each named configuration resource with `--resource NAME=/local/path`; XR1 uses `weights` and `tokenizer`, for example. Missing resources produce an explicit error. See the [environment and resource guide](docs/CONDA-TRAINING.md#2-download-data-and-provide-model-inputs) for method-specific paths.

### 5. Select data and a training configuration

Check the environment, then select a configuration and existing data. For XR1 Main/H10:

```bash
python tools/train.py XR1 --check-env
python tools/train.py XR1 --config configs/train/XR1.json --task H10 \
  --data "$DOJO_DATA_HOME/dataset/Humanoid-Main%20/Apartment/H10/50hz" \
  --gpus 0,1,2,3,4,5,6,7 --output "$PROJECT/runs/xr1-h10-train"
```

Replace the directory after `--data` with your own path. Official data uses the frozen manifest by default; your own compatible data uses `--data-verification structure`. Choose a new `--output` directory for each run. The public launcher invokes the selected method's own Conda Python automatically.

Select the corresponding configuration for other methods. Replace `/path/to/data/...` below with a real path. Psi0 uses existing 30 Hz data; the remaining methods use 50 Hz:

```bash
python tools/train.py Psi0 --config configs/train/Psi0.json --task H10 \
  --data /path/to/data/H10/30hz --gpus 0,1,2,3,4,5,6,7 --output "$PROJECT/runs/psi0-h10-train"
python tools/train.py pi05 --config configs/train/pi05.json --task H10 \
  --data /path/to/data/H10/50hz --gpus 0,1,2,3,4,5,6,7 --output "$PROJECT/runs/pi05-h10-train"
python tools/train.py GR00T --config configs/train/GR00T.json --task H10 \
  --data /path/to/data/H10/50hz --gpus 0 --output "$PROJECT/runs/gr00t-h10-train"
python tools/train.py FastWAM --config configs/train/FastWAM.json --task H10 \
  --data /path/to/data/H10/50hz --gpus 0,1,2,3,4,5,6,7 --output "$PROJECT/runs/fastwam-h10-train"
python tools/train.py XiaomiXR1 --config configs/train/XiaomiXR1.json --task H10 \
  --data /path/to/data/H10/50hz --gpus 0,1,2,3,4,5,6,7 --output "$PROJECT/runs/xiaomixr1-h10-train"
```

Run methods sequentially when sharing GPUs. The launcher rejects occupied GPUs. After a successful run, inspect `exit.json`, `training.json`, `checkpoint-manifest.json`, and `train.log` in the output directory. `training.json` points to the actual saved native weights.

The 40,000-update defaults in `configs/train/` extend the existing H10 adapters; they do not establish reproduction of the paper's multitask recipes or convergence. To change update count, batch size, or other parameters, copy the corresponding JSON and pass it with `--config`. Original scene and specialized-suite recipes remain in `benchmark/recipes/`. Directory names alone do not establish matching batches, seeds, or schedulers. Main supports public tasks H01–H10, O01–O10, R01–R10, and I01–I10; the registry resolves their numbering.

Checkpoint resume has not been accepted for the unified training entry point; it explicitly rejects `--resume`. See the [training entry guide](portable/conda_training/README.md) for full usage.

### 6. Evaluate training results on Main

Evaluation runs three local processes: **policy inference → simulation and control → Isaac camera rendering**. Each uses its own Python and communicates locally. One launcher command manages their lifecycles; three separate terminals are unnecessary.

Download this project's [pinned runtime distribution](https://github.com/GuoErXing/Humanoid_clear/releases/tag/conda-runtime-v1), then install the shared evaluation environments:

```bash
mkdir -p "$PROJECT/downloads"
curl -fL --retry 3 \
  -o "$PROJECT/downloads/humanoiddojo-sim-cp311-linux-x86_64-v1.zip" \
  https://github.com/GuoErXing/Humanoid_clear/releases/download/conda-runtime-v1/humanoiddojo-sim-cp311-linux-x86_64-v1.zip
export SIM_RUNTIME_ZIP="$PROJECT/downloads/humanoiddojo-sim-cp311-linux-x86_64-v1.zip"
python3 tools/setup_evaluation.py sim --sim-runtime "$SIM_RUNTIME_ZIP"
python3 tools/setup_evaluation.py isaac
```

The pinned original `sim` build uses Python 3.11.18. **Do not substitute Python 3.12 or another ONNX Runtime version.** The ZIP is a project-derived wheelhouse with explicit provenance. The installer verifies the ZIP, all 17 wheels, and the installed original files/build identity before installing into a new Conda environment. It is not a prepackaged container. See [runtime-lock.json](environments/conda/sim/runtime-lock.json).

Prepare the shared scenes, SONIC controller, and reference runtime. For private or gated resources, append `--token-file /private/path/hf-token` to the corresponding download command:

```bash
mkdir -p "$DOJO_EVAL_HOME"
python3 -I -B portable/xr1_h01/fetch.py \
  --output "$DOJO_EVAL_HOME/downloads/xr1"
python3 -I -B portable/xr1_h01/install.py \
  --archive "$DOJO_EVAL_HOME/downloads/xr1/xr1-h01-741-v1-assets.tar.gz" \
  --workspace "$DOJO_EVAL_HOME/xr1-runtime"
python3 -I -B tools/scenes.py download --bundle full40-render-control \
  --output "$DOJO_EVAL_HOME/downloads/scenes"
python3 -I -B tools/assemble_scene_bundle.py --bundle full40-render-control \
  --archive "$DOJO_EVAL_HOME/downloads/scenes/full40-render-control-assets.tar.gz" \
  --output "$DOJO_EVAL_HOME/full40"
python3 -I -B tools/prepare_scene_bundle.py verify --delivery "$DOJO_EVAL_HOME/full40"
```

These commands prepare pinned resources. Later commands select the task and model. Output directories must be new. Original dependencies and versions are listed in the [Conda evaluation installation guide](portable/evaluation/README.md#1-install-the-evaluation-runtime).

Once the resources are ready:

```bash
python3 -I -B evaluate.py configure --backend conda \
  --reference-runtime "$DOJO_EVAL_HOME/xr1-runtime" \
  --scene-bundle "$DOJO_EVAL_HOME/full40" \
  --workspace "$PROJECT/runs/evaluation" \
  --sim-python "$PROJECT/envs/eval-sim/bin/python" \
  --isaac-python "$PROJECT/envs/eval-isaac/bin/python" --gpu 0
python3 -I -B evaluate.py prepare --tasks H10
python3 -I -B evaluate.py export --model XR1 \
  --checkpoint "$PROJECT/runs/xr1-h10-train" \
  --output "$PROJECT/runs/xr1-h10-export"
python3 -I -B evaluate.py run --task H10 --episodes 1 \
  --model-config "$PROJECT/runs/xr1-h10-export/model.json" \
  --checkpoint "$PROJECT/runs/xr1-h10-export/checkpoint"
python3 -I -B evaluate.py summarize
```

Export preserves the actual training normalization, FPS, and horizon. Use the exported `model.json` and `checkpoint` together. Do not overwrite a checkpoint's action clock with an older preset, especially FastWAM stride1/stride5 or Xiaomi 30/50 Hz presets.

Episodes retain the original random initialization, action processing, physics parameters, and terminal verdict. The original terminal outcome determines success rate. An independent stage observer writes `simulation/stage-score.json`; its protocol is reported separately from terminal SR. Short smoke tests, short-training checkpoints, and individual episodes are not formal aggregate benchmark results.

Inspect tasks and run offline scoring:

```bash
python3 tools/tasks.py --suite main
python3 tools/score.py --suite main --check
python3 tools/score.py --suite main \
  --input /path/to/physical-observer-evidence --output /path/to/new-scoring-output
```

The [scoring guide](extensions/scoring/README.md) describes the physical evidence required by each protocol. Model action files alone are insufficient for complete task scoring.

### 7. Dex, Tac, and Real

These suites retain their own training branches, action order, tactile inputs, and scoring rules. Inspect tasks first:

```bash
python3 tools/tasks.py --suite dex
python3 tools/tasks.py --suite tac
python3 tools/tasks.py --suite real
```

#### 7.1 Prepare five-finger or gripper training data

Existing original prepared views can be used directly. When only official raw data is available, generate the same views in the selected method's Conda environment. For GR00T five-finger data:

```bash
python3 tools/prepare_training_data.py GR00T --suite Dex --variant fivefinger \
  --env-prefix "$PROJECT/envs/gr00t" \
  --raw-data "$DOJO_DATA_HOME/dataset/Humanoid-Tac" \
  --canonical-info "$DOJO_DATA_HOME/dataset/Humanoid-Tac/gripper/H05/30hz/meta/info.json" \
  --output "$PROJECT/runs/prepare-gr00t-fivefinger"
```

After completion, open `prepared-receipt.json` and use the actual `prepared_view` path as `--prepared-data` below. This calls the original converter without resampling or splitting data. Original five-finger data is stored under `Humanoid-Tac/five-finger`; enabling touch distinguishes logical Dex and Tac. Gripper data is under `Humanoid-Tac/gripper`; select `--suite Tac --variant gripper` with its raw root. The original joint order requires the `canonical-info` above; metadata from another robot is incompatible.

For tactile data, explicitly provide the actual `Humanoid-Tac` root and check `observation.tactile.tacmap` and contact values across complete episodes. Historical download manifests may still label gripper data `Humanoid-Dex/gripper`; use the actual path for that layout while retaining the pinned file SHA values. Directory names do not establish tactile content.

See the [native-v4 guide](portable/conda_training/specialized/native_v4/README.md) for data, resource bindings, and original formal recipes for GR00T, FastWAM, π0.5, and XiaomiXR1. FastWAM also requires the separate T5 cache preparation described there. Xiaomi native-v4 additionally requires the original FusedAdam artifact from the [pinned extension installation steps](docs/MODEL-INPUTS.md#5-original-native-v4-video-libraries-and-pinned-xiaomi-extension), preserving the original binary SHA checks.

#### 7.2 Launch an original training branch

First install the video runtime shared by the original training branches:

```bash
python3 tools/setup_training_runtime.py
```

This is a separate Conda library prefix built from the original upstream FFmpeg6/C++ packages, rather than a copy of an old environment. See [video runtime installation](environments/conda/native-video/README.md). After preparing the selected method's weights, launch the original GR00T Dex recipe, for example:

```bash
python tools/train.py GR00T --specialized native-v4 --suite Dex \
  --variant fivefinger --data-verification structure \
  --legacy-root "$PROJECT" \
  --resource runtime="$PROJECT/envs/native-video" \
  --resource weights="$PROJECT/models/gr00t/weights" \
  --resource hub="$PROJECT/models/hub" \
  --prepared-data /actual/path/from/prepared_view \
  --gpus 0,1,2,3,4,5,6,7 \
  --output "$PROJECT/runs/gr00t-dex-train"
```

`--legacy-root` identifies your own local resource layout; access to the old training server is not required. Bind other layouts explicitly with `--resource NAME=/local/absolute/path` as described in that guide. Missing weights are not downloaded and another environment's `site-packages` is not reused. Here, `--data-verification structure` explicitly checks the prepared contract only; the preceding raw conversion separately verifies the original inventory.

This entry point defaults to the original 40,000-update recipe. Follow the corresponding native trainer's arguments to change training scale. Tactile training retains the original gradient, parameter-change, and effect checks.

XR1/Psi0 five-finger training uses the original post-DiT branch, for example:

```bash
python tools/train.py XR1 --specialized wuji-postdit --suite Dex \
  --data "$DOJO_DATA_HOME/dataset/Humanoid-Tac/five-finger" \
  --resource weights="$PROJECT/models/xr1/stage2" \
  --resource tokenizer="$PROJECT/models/xr1/tokenizer" \
  --gpus 0,1,2,3,4,5,6,7 --output "$PROJECT/runs/xr1-dex-formal"
```

This starts the formal 40k training recipe. For data inspection first, append `--diagnostic-mode loader` and choose another output directory. Psi0 resources are named `weights` and `clip`; select `--suite Tac` to enable original five-finger touch. See the [XR1/Psi0 five-finger guide](portable/conda_training/specialized/postdit/README.md) for original frequency, batch, diagnostic, and checkpoint rules.

#### 7.3 Evaluate Dex/Tac

For your newly trained checkpoints, follow the [self-trained model evaluation guide](docs/SELFTRAINED-SUITES.md), using the actual saved step and your own task, normalization, and preprocessing assets.

Main uses `evaluate.py`. Five-finger evaluation uses the separate `tools/evaluate_suite.py`, retaining state 72/action 104, original five-finger SONIC, Isaac training views, and stage scoring. Follow the [complete five-finger Conda steps](runtime/suites/dex_tac/README.md#native-conda-wuji104-entry) to create `eval-wuji`, download the original fixed scenes, compile the scoring reader, and select a real model profile. That guide includes CPU checks, model runs, and log-rescoring commands.

Initial states default to `fixed-delivery`. The S04 start position/orientation in `english-assets` differs and must be selected explicitly and reported separately. Legacy profiles retain their step 40000, fixed-task, and execution-cadence restrictions. Self-trained native-v4 profiles read the actual saved step and select the schedule by model.

#### 7.4 Real software, data, and training

Real provides deployment, data collection, and training workflows without task scoring. Follow the [Real guide](docs/REAL.md) to create the CPU software environment, prepare original calibrations and Python dependencies, check collection software and existing 30 Hz data, and select a training branch. Psi0 retains its original Real160 recipe. Native-v4 Real160/200 data versions are documented separately. XR1's original Real46 branch and added Real43 extension are recorded separately without claiming equivalence. Hardware deployment uses the original SONIC/Unitree interfaces.

### 8. Connect your own model

For one of the six existing architectures, train with step 5 and export with step 6. For a new architecture, generate a template first:

```bash
python3 -I -B evaluate.py init-adapter --name MyPolicy --output "$PROJECT/runs/my-adapter"
```

Edit the generated Python to implement model loading, `reset`, `predict`, and `close`, and specify your model's Conda Python in `model.json`. Then run:

```bash
python3 -I -B evaluate.py run --task H10 \
  --model-config "$PROJECT/runs/my-adapter/model.json" \
  --policy-python /path/to/model-conda/bin/python --checkpoint /path/to/checkpoint
```

The template raises `NotImplementedError` until a real model is implemented. Main inputs include RGB images and joint states; outputs are physical actions `[horizon, 78]` (SONIC64 plus 14 hand targets). The adapter owns normalization and model-output conversion. See the [custom model contract](portable/evaluation/README.md#3-connect-your-own-model) for fields and joint order. Dex/Tac/Real retain separate contracts; truncation or padding does not make them compatible.

Use the [suite-specific templates](examples/custom_policy/suites/README.md) for your Dex/Tac model: five-finger state 72/action 104, or gripper state 46/action 78 with 66 tactile values. Implement loading and prediction, connect `Custom-wuji` or the gripper entry to the original scenes and scorer, and validate the actual model output and score in a closed-loop run.

### 9. Troubleshooting

| Symptom | Action |
|---|---|
| `conda` not found | Open a new terminal or source your `miniconda3/etc/profile.d/conda.sh` |
| Environment directory exists | Resume an interrupted installation with that installer's `--resume`; choose a new directory for training outputs |
| Data not found | Check `meta/info.json`, Main's `%20` directory name, and the selected 30/50 Hz view |
| HTTP 401 / 403 | Confirm access to the model/dataset and use the download tool's supported authentication method |
| `Resource missing` | Provide the configured initial weights, tokenizer, and auxiliary resources for that model |
| CUDA OOM | Check GPU usage with the original eight-GPU recipe; record any batch/accumulation changes |
| `nvcc` not found | Complete the selected environment's CUDA toolkit installation; for an existing matching toolkit, pass training `--cuda-home /absolute/path/to/toolkit` containing `bin/nvcc` |
| π0.5 JAX crash | Run `--check-env` first; if needed, explicitly select an existing CUDA compatibility library with `--cuda-compat-lib`, as described in the environment guide |
| Isaac cannot initialize RTX | Check the RTX GPU, driver, and Vulkan/EGL; A800 does not provide the required RTX renderer |
| Pinned simulation runtime missing | Download the CP311 ZIP from Releases and pass `--sim-runtime`; keep the pinned package versions |
| Incomplete scoring evidence | Check the fields required by the scoring protocol; model outputs and complete physics logs provide different evidence |

### 10. Code layout and comparison evidence

| Location | Contents |
|---|---|
| `tools/` | Installation, training, task discovery, scoring, and regression entry points |
| `environments/conda/` | Separate model environments and shared evaluation environments |
| `configs/smoke/`, `configs/train/` | Short-training and long-training configurations |
| `policies/` | Integration references and current scope for eight methods |
| `benchmark/tasks/`, `benchmark/recipes/` | Suite registry and original task/training recipes |
| `portable/` | Model training, evaluation, and Real software tools |
| `runtime/`, `extensions/scoring/` | Original scenes, controllers, and versioned scoring rules |
| `resources/`, `validation/` | Pinned inventories, baseline identities, and scoped validation evidence |

Source preservation, training numerics, inference, control, and scoring are recorded separately; passing one does not establish the others:

```bash
conda env create -f environments/verification.yml
conda activate dojo-cpu-verification
python3 tools/verify_refactor.py \
  --baseline /path/to/unmodified-original-checkout --output /path/to/new-regression-report
```

This runs original/current CPU regressions and frozen-source checks; it does not automatically establish GPU closed-loop or real-hardware acceptance. Native trainers, model sources, and required compatibility directories remain to preserve behavior and provenance. See [LICENSE](LICENSE) and [THIRD_PARTY.md](THIRD_PARTY.md).

See the [acceptance record](docs/ACCEPTANCE.md) and [acceptance matrix](resources/acceptance-matrix.json) for results and their scope.

## 📖 Documentation

| Guide | Description |
| :--- | :--- |
| [Unified Evaluation](portable/evaluation/README.md) | Fresh random starts, six model loaders, custom adapters, and Python closed-loop evaluation commands. |
| [Scene/Controller Bootstrap](portable/xr1_h01/README.md) | Pinned XR1 supporting runtime, controller resources, and historical replay details. |
| [Scene Asset Installation](docs/SCENE-ASSET-INSTALLATION.md) | Assemble HF scene resources with verified Git-managed code and configuration. |
| [HF Resource Boundary](docs/HF-RESOURCE-BOUNDARY.md) | Verified scene inventories, manifest corrections, and file-level HF/GitHub separation plan. |
| [Runtime Acceptance](docs/RUNTIME-ACCEPTANCE.md) | Minimal training and inference verification records across supported baseline policies. |
| [Conda Training](docs/CONDA-TRAINING.md) | Six pinned environments, installation, model inputs, GPU selection, and short training commands. |
| [Current Scope](docs/CURRENT-SCOPE.md) | Detailed breakdown of verified modules, supported models, and release boundaries. |
| [CPU Quickstart](docs/QUICKSTART.md) | Containerized CPU verification workflow for task numbering, scenes, and scoring contracts. |
| [Third-Party Licenses](THIRD_PARTY.md) | Upstream model, simulator, and asset license attributions and notices. |

## 🗂️ Repository Structure

```text
src/               humanoiddojo CLI package source
dist/              prebuilt zero-dependency CLI wheel
benchmark/         task definitions (40 core tasks / 129 stages), manifests, and model method archives
datasets/          Dataset (v1.0) file manifests and checksums
policies/          isolated policy wrappers and runtime configs
evaluate.py        unified randomized closed-loop evaluation launcher
portable/          evaluation adapters and reproduction pipelines (xr1_h01, psi0, xr1, native model snapshots)
runtime/           Git-managed scene runtime code and configuration
resources/         model status, scene bundle manifests, and delivery configs
environments/      per-model Conda definitions and pinned dependencies
configs/           accepted H10 training configurations
docs/              runtime acceptance, training preparation, and release documentation
tools/             candidate integrity, dataset, scene, and model runtime utilities
tests/             CPU contract and conversion boundary tests
third_party/       preserved upstream license notices and asset audits
```

## 🏆 Leaderboard

View live simulation and real-world rankings across all benchmark suites on the [HumanoidDojo Leaderboard](https://humanoiddojo.github.io/leaderboard/).

## 📝 Citation

If you find **HumanoidDojo** useful in your research, please consider citing our paper:

```bibtex
@article{guo2026humanoiddojo,
  title   = {HumanoidDojo: A Comprehensive Humanoid Loco-Manipulation Benchmark for Whole-Body Coordination and Long-Horizon Tasks},
  author  = {Guo, Erxin and Kang, Jiaxu and Huang, Yucheng and Pei, Jiangbo and Wen, Feifan and Chen, Senrong and Sun, Maosheng and Wei, Yujie and Guan, Zerong and Li, Kaiyang and Song, Xuhua and Zheng, Wenxun and Zhou, Shangchen and Cao, Guiping and Guan, Weili and Zhang, Ruiheng and Su, Xiu and Long, Xiaoxiao and Zhang, Qiang and Zhao, Sicheng and Xia, Xiaobo and Yang, Jufeng and Zhao, Bo and Liu, Tongliang and Lin, Liang and Lu, Cewu and Gong, Yihong and Wang, Tianmiao and Yang, Shuo},
  journal = {arXiv preprint arXiv:2612.11989},
  year    = {2026},
  url     = {https://humanoiddojo.github.io/}
}
```

## 🙏 Acknowledgements

HumanoidDojo builds upon [Isaac Sim](https://developer.nvidia.com/isaac/sim), [MuJoCo](https://mujoco.org/), [robosuite](https://robosuite.ai/), [RoboCasa](https://robocasa.ai/), [HumanoidBench](https://humanoidbench.github.io/), [NVIDIA GEAR-SONIC](https://huggingface.co/nvidia/GEAR-SONIC), [OpenPI (π0.5)](https://github.com/Physical-Intelligence/openpi), [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T), Psi0, XR-1, FastWAM, and Xiaomi-Robotics-1. We sincerely thank the authors and open-source robotics community for their foundational contributions.

For questions, bug reports, or collaboration inquiries, please open an issue on [GitHub Issues](https://github.com/HumanoidDojo/HumanoidDojo-Benchmark/issues) or see [CONTRIBUTING.md](CONTRIBUTING.md).

## ⚖️ License

- **GitHub Repository Code**: Original code in this repository is released under the [MIT License](LICENSE).
- **Hugging Face Datasets & Scenes**: Datasets ([`HumanoidLab/HumanoidDojo`](https://huggingface.co/datasets/HumanoidLab/HumanoidDojo)) and scene archives ([`HumanoidLab/HumanoidDojo-Scenes`](https://huggingface.co/datasets/HumanoidLab/HumanoidDojo-Scenes)) are released under the **Apache-2.0 License**.
- **Third-Party Components**: Upstream models, simulator components, and third-party assets retain their respective original licenses; see [THIRD_PARTY.md](THIRD_PARTY.md) for full details.

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10+-475569?style=flat-square&logo=python&logoColor=white&labelColor=64748b" height="22"/>&nbsp;
  <img alt="Isaac Sim 5.1" src="https://img.shields.io/badge/Isaac_Sim-5.1-475569?style=flat-square&logo=nvidia&logoColor=76B900&labelColor=64748b" height="22"/>&nbsp;
  <img alt="Unitree G1" src="https://img.shields.io/badge/Robot-Unitree_G1-475569?style=flat-square&labelColor=64748b" height="22"/>&nbsp;
  <img alt="Code License MIT" src="https://img.shields.io/badge/Code-MIT-475569?style=flat-square&labelColor=64748b" height="22"/>&nbsp;
  <img alt="Data License Apache-2.0" src="https://img.shields.io/badge/Data-Apache--2.0-475569?style=flat-square&labelColor=64748b" height="22"/>
</p>

Office, Retail and Factory now use the unchanged 741 visual assets through all compatibility entries. See [visual asset integration](docs/SCENE-VISUALS.md) for task mapping and validation boundaries.

## December 8, 2026 Updates

Validated S04 fixed initial states, five-finger first-frame warmup, per-task visibility rules, Hugging Face prompt alignment, and updated H03/O04 final scoring rules have been synced. Please re-assemble scenes using the current download manifests. See [Runtime & Update Notes](docs/LOCAL-CHANGES-20261208.md) and the [44-Task Condition Catalog](benchmark/public/TASKS.md).
