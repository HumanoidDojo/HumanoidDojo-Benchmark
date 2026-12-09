<div align="center">

<img src="https://humanoiddojo.github.io/assets/logo-light.png" alt="HumanoidDojo" width="320"></img>

<h2 align="center">HumanoidDojo: A Comprehensive Humanoid Loco-Manipulation Benchmark for Whole-Body Coordination and Long-Horizon Tasks</h2>

<p align="center">
  <a href="https://humanoiddojo.github.io/"><img src="https://img.shields.io/badge/Website-HumanoidDojo-2D5FD9?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Website" height="28"/></a>
  <a href="https://arxiv.org/abs/2612.11989"><img src="https://img.shields.io/badge/arXiv-2612.11989-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv" height="28"/></a>
  <a href="https://humanoiddojo.github.io/docs/"><img src="https://img.shields.io/badge/Docs-User_Guide-0F766E?style=for-the-badge&logo=readthedocs&logoColor=white" alt="Docs" height="28"/></a>
  <a href="https://github.com/HumanoidDojo/HumanoidDojo-Benchmark"><img src="https://img.shields.io/badge/GitHub-Code-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub" height="28"/></a>
  <a href="https://huggingface.co/datasets/HumanoidLab/HumanoidDojo"><img src="https://img.shields.io/badge/Hugging_Face-Dataset-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Dataset" height="28"/></a>
  <a href="https://huggingface.co/datasets/HumanoidLab/HumanoidDojo-Scenes"><img src="https://img.shields.io/badge/Hugging_Face-Scenes-FF9D00?style=for-the-badge&logo=huggingface&logoColor=white" alt="Scenes" height="28"/></a>
  <a href="https://humanoiddojo.github.io/leaderboard/"><img src="https://img.shields.io/badge/Leaderboard-Rankings-7C3AED?style=for-the-badge&logo=googlescholar&logoColor=white" alt="Leaderboard" height="28"/></a>
</p>

</div>

## 📣 News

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
- 🎥 **Verified Isaac Sim PathTracing reproduction** — ships a turnkey reproduction entry ([`portable/xr1_h01/README.md`](portable/xr1_h01/README.md)) for XR-1 H01/01 with pinned Hugging Face commits, SHA-256 verification, official NVIDIA GEAR-SONIC controllers, and Dockerized runtime.
- 🧠 **Unified multi-model baseline recipes** — provides isolated training/inference entries and method archives for 8 generalist policies (`π0.5`, `GR00T`, `Psi0`, `XR-1`, `FastWAM`, `Xiaomi-Robotics-1`, `StarVLA`, `OpenWAM`), with per-model status tracked in [`resources/model-status.json`](resources/model-status.json).
- 🛡️ **Zero-dependency verification CLI** — lightweight Python 3.10+ CLI (`humanoiddojo`) for environment diagnostics, Dataset (v1.0) manifest inspection, SHA-256-verified scene downloads, and isolated training/inference dispatch.

## 📊 Benchmark Suites

| Suite | Tasks | Verifiable Stages | Demos | Robot & Sensors | Description |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **HumanoidDojo-Main** | 40 | 129 | 2,000 | Unitree G1 + Dex3-1 | 4 core environments: Apartment (Home), Office, Retail, and Factory (Industry) |
| **HumanoidDojo-Dex** | 4 | 12 | 200 | Unitree G1 + 20-DoF Wuji Hand v1 | Dexterous five-finger manipulation in `Store_Right80` |
| **HumanoidDojo-Tac** | 8 | 23 | 400 | Unitree G1 + Dex3-1 (`3×11`) & Wuji (`24×32` TacMaps) | Contact-depth tactile manipulation suite |
| **HumanoidDojo-Real** | 4 | Binary SR | 200 | Physical Unitree G1 + ZED Mini + SONIC WBC | Real-world evaluation across RW1–RW4 |

## 🚀 Quick Start

### 1. Clone & Install the Main CLI

The main CLI requires **Python 3.10+** with zero machine learning dependencies. Keep your workspace directory separate from the repository directory:

```bash
git clone https://github.com/HumanoidDojo/HumanoidDojo-Benchmark.git
cd HumanoidDojo-Benchmark

python3 -m venv /path/to/workspace/cli-env
/path/to/workspace/cli-env/bin/python -I -m pip install --no-index --no-deps ./dist/humanoiddojo-0.1.0rc7-py3-none-any.whl
/path/to/workspace/cli-env/bin/python -I -B -m humanoiddojo.cli --repo "$(pwd)" doctor
/path/to/workspace/cli-env/bin/python -I -B -m humanoiddojo.cli --repo "$(pwd)" check
```

> Installing the CLI does not install CUDA, simulator runtimes, or model weights. On Windows, enable long paths (`git config --global core.longpaths true`) before cloning.

### 2. Datasets, Scenes & Model Entrypoints

- **Dataset (v1.0)**: [HumanoidLab/HumanoidDojo](https://huggingface.co/datasets/HumanoidLab/HumanoidDojo) (50 demonstrations per task)
- **Scene Assets (`v1.0`)**: [HumanoidLab/HumanoidDojo-Scenes](https://huggingface.co/datasets/HumanoidLab/HumanoidDojo-Scenes) (`scenes/v1.0/`)

```bash
# Download asset-only v1.0 scene bundles from Hugging Face
pip install -U huggingface_hub
hf download HumanoidLab/HumanoidDojo-Scenes \
  --repo-type dataset \
  --include "scenes/v1.0/*" \
  --local-dir /path/to/workspace/scenes

# Inspect datasets, models, and isolated training/inference CLI entries
humanoiddojo --repo /path/to/HumanoidDojo-Benchmark data --help
humanoiddojo --repo /path/to/HumanoidDojo-Benchmark scenes list
humanoiddojo --repo /path/to/HumanoidDojo-Benchmark models
humanoiddojo --repo /path/to/HumanoidDojo-Benchmark train pi05 -- --help
humanoiddojo --repo /path/to/HumanoidDojo-Benchmark infer GR00T -- --help
```

Scene archives contain assets only. Assemble them with the Git-managed code using [Scene Asset Installation](docs/SCENE-ASSET-INSTALLATION.md). All downloaded archives are verified against pinned sizes and SHA-256 checksums (`SHA256SUMS`). Base and trained model checkpoints are obtained separately according to each model's instructions.

### 3. XR-1 H01/01 Closed-Loop Reproduction

See the [XR-1 H01/01 Reproduction Guide](portable/xr1_h01/README.md) for end-to-end scene download, `checkpoint-40000` verification, official NVIDIA GEAR-SONIC controller setup, Isaac Sim PathTracing rendering, and frozen-seed rollout execution.

## 📖 Documentation

| Guide | Description |
| :--- | :--- |
| [XR-1 H01/01 Reproduction](portable/xr1_h01/README.md) | Verified H01/01 box-carrying scene download, Docker build, and Isaac Sim PathTracing rollout. |
| [Scene Asset Installation](docs/SCENE-ASSET-INSTALLATION.md) | Assemble HF scene resources with verified Git-managed code and configuration. |
| [HF Resource Boundary](docs/HF-RESOURCE-BOUNDARY.md) | Verified scene inventories, manifest corrections, and file-level HF/GitHub separation plan. |
| [Runtime Acceptance](docs/RUNTIME-ACCEPTANCE.md) | Minimal training and inference verification records across supported baseline policies. |
| [Training Preparation](docs/TRAINING-PREPARATION.md) | Isolated worker setup, Dataset (v1.0) preparation, and external weight acquisition. |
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
portable/          turnkey reproduction pipelines (xr1_h01, psi0, xr1, native model snapshots)
runtime/           Git-managed scene runtime code and configuration
resources/         model status, scene bundle manifests, and delivery configs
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

Validated S04 fixed initial states, five-finger first-frame warmup, per-task visibility rules, Hugging Face prompt alignment, and updated H03/O04 final scoring rules have been synced. Please re-assemble scenes using the current download manifests. See [Runtime & Update Notes](docs/LOCAL-CHANGES-20261208.md) and the [44-Task Condition Catalog](docs/task-catalog/index.html).
