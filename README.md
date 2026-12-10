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

### 1. Clone and download the dataset

Use Linux with Conda, an NVIDIA driver, FFmpeg, and C/C++ build tools installed. Run commands from the repository root. `PROJECT` is the checkout folder: training environments, data, weights, and results stay inside it. Evaluation runtime assets are installed separately as described below.

```bash
git clone https://github.com/HumanoidDojo/HumanoidDojo-Benchmark.git
cd HumanoidDojo-Benchmark
export PROJECT="$PWD"

python -I -B tools/dataset.py download --bundle full --output "$PROJECT/data"
python -I -B tools/dataset.py verify --bundle full --output "$PROJECT/data"
```

Data comes from [HumanoidLab/HumanoidDojo](https://huggingface.co/datasets/HumanoidLab/HumanoidDojo). If authentication is required, add `--token-file /absolute/private/hf-token` to the download command; keep the token outside Git. The downloader verifies pinned file sizes and SHA256 hashes.

### 2. Prepare scene assets for evaluation

Download [HumanoidLab/HumanoidDojo-Scenes](https://huggingface.co/datasets/HumanoidLab/HumanoidDojo-Scenes) and assemble the assets with this repository's runtime using the [Scene Asset Installation guide](docs/SCENE-ASSET-INSTALLATION.md). Assets alone are not a runnable simulator. Training from recorded demonstrations does not require starting Isaac Sim.

### 3. Install a Conda environment and start training

Training now uses **six independent Conda environments**, with no Docker training dependency. Install one environment, or replace `XR1` with `all` to install all six sequentially:

```bash
python tools/setup_training.py XR1
conda activate "$PROJECT/envs/h10-xr1"
```

For XR1, download the official initialization weights and tokenizer:

```bash
python portable/xr1/fetch_inputs.py --repo "$PROJECT" --bundle stage2 \
  --output "$PROJECT/models/xr1/stage2" --receipt "$PROJECT/models/xr1/stage2-receipt.json"
python portable/xr1/fetch_inputs.py --repo "$PROJECT" --bundle tokenizer \
  --output "$PROJECT/models/xr1/tokenizer" --receipt "$PROJECT/models/xr1/tokenizer-receipt.json"
python tools/train.py XR1 --gpus 0,1,2,3,4,5,6,7 --steps 2
```

Each model has its own input weights and configuration. After installing that model's environment and providing its inputs, use:

| Model | Installation | Training command |
|---|---|---|
| XR1 | `python tools/setup_training.py XR1` | `python tools/train.py XR1 --gpus 0,1,2,3,4,5,6,7 --steps 2` |
| Psi0 | `python tools/setup_training.py Psi0` | `python tools/train.py Psi0 --gpus 0,1,2,3,4,5,6,7 --steps 2` |
| pi05 | `python tools/setup_training.py pi05` | `python tools/train.py pi05 --gpus 0,1,2,3,4,5,6,7 --steps 2` |
| FastWAM | `python tools/setup_training.py FastWAM` | `python tools/train.py FastWAM --gpus 0,1,2,3,4,5,6,7 --steps 2` |
| GR00T | `python tools/setup_training.py GR00T` | `python tools/train.py GR00T --gpus 0 --steps 2` |
| XiaomiXR1 | `python tools/setup_training.py XiaomiXR1` | `python tools/train.py XiaomiXR1 --gpus 0,1,2,3,4,5,6,7 --steps 2` |

The launcher selects the correct Conda Python automatically. Use `--config /absolute/path/to/config.json` to select training settings. Results go to `runs/`; existing environments and run directories are not overwritten.

All six passed **two-update H10 training smoke tests** with checkpoint saving. The adapter currently supports 1–50 updates, not full convergence or resume validation. The fresh-machine installer has not yet been exercised end to end. See [Conda Training](docs/CONDA-TRAINING.md) for exact dependency pins, required weights, GPU requirements, pi05 driver compatibility, and validation limits. StarVLA and OpenWAM are not included.

### 4. Evaluate a trained policy

Use the unified Python launcher for closed-loop evaluation with a selected checkpoint and public task ID. Complete the [evaluation setup](portable/evaluation/README.md#1-install-the-evaluation-runtime) first: install the scene/controller runtime, assemble the full40 scenes, build an inference image, and install Isaac Sim. These evaluation environments are separate from the Conda training environments above.

From the repository root, configure the installed resources once. The guide uses the following external resource directory:

```bash
export PROJECT="$PWD"
export DOJO_EVAL_HOME="$HOME/.local/share/humanoiddojo-evaluation"
python3 -I -B evaluate.py configure \
  --reference-runtime "$DOJO_EVAL_HOME/xr1-runtime" \
  --scene-bundle "$DOJO_EVAL_HOME/full40" \
  --workspace "$PROJECT/runs/evaluation" \
  --isaac-python "$DOJO_EVAL_HOME/isaac-env/bin/python"
```

For an XR1-compatible trained policy, create a model configuration using the implemented XR1 loader. The display name is arbitrary; it does not require registration:

```bash
python3 -I -B evaluate.py init-adapter \
  --from-model XR1 --name MyTrainedPolicy \
  --output "$DOJO_EVAL_HOME/my-model"
python3 -I -B evaluate.py prepare --tasks H01

# Set this to your compatible trained checkpoint directory (see the guide).
export CHECKPOINT="$PROJECT/models/xr1-h01"
python3 -I -B evaluate.py run \
  --model-config "$DOJO_EVAL_HOME/my-model/model.json" \
  --checkpoint "$CHECKPOINT" \
  --task H01 --episodes 1
```

Each episode generates a fresh valid random start according to the task rules. Use `--tasks H01 R01` for several tasks, `--episodes 5` for five new starts per task, or `--preflight-only` for a checkpoint-free simulation check. Weights must match the selected adapter's architecture, normalization, and action contract; they are not included in this repository.

For built-in loaders, `--model XR1` can replace `--model-config ...`. Presets are XR1, Psi0, GR00T, pi05, XiaomiXR1, and FastWAM. For a new architecture, generate and implement the [custom adapter interface](portable/evaluation/README.md#3-connect-your-own-model); no built-in model name is required. Results, trajectories, seeds, and logs are written to the configured workspace. `python3 -I -B evaluate.py summarize` reports completed runs. Task success is determined by physical scoring, separately from program execution.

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
