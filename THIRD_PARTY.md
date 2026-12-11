# Third-Party Notices and Licensing

## 1. Repository Code vs. Third-Party Components

- **Original Repository Code**: Original code created by the HumanoidDojo authors in this repository is licensed under the root [MIT License](LICENSE).
- **Datasets & Scene Asset Archives**: Official demonstration datasets ([`HumanoidLab/HumanoidDojo`](https://huggingface.co/datasets/HumanoidLab/HumanoidDojo)) and `scenes/v1.0/` asset bundles ([`HumanoidLab/HumanoidDojo-Scenes`](https://huggingface.co/datasets/HumanoidLab/HumanoidDojo-Scenes)) distribute original HumanoidDojo scenes, task configurations, and assembly scripts under **Apache-2.0**, while embedded third-party assets retain their respective upstream licenses.
- **No Blanket Re-Licensing**: The root MIT License does **not** override upstream licenses in third-party subdirectories, nor does it grant MIT rights over external model weights, third-party CAD/mesh assets, or vendor binaries.

## 2. Upstream Policy, Simulator, and Controller Sources

Preserved upstream `LICENSE`, `NOTICE`, and attribution files are indexed in [`benchmark/manifests/license-files.json`](benchmark/manifests/license-files.json), [`third_party/scene-notices/`](third_party/scene-notices/), and [`benchmark/manifests/source-versions.json`](benchmark/manifests/source-versions.json):

- **Baseline Policies**: Fixed source snapshots and adapters for `Psi0` ([`portable/psi0/`](portable/psi0/)), `XR-1` ([`portable/xr1/source-supplement/`](portable/xr1/source-supplement/) under [`benchmark/sources/models/XR-1/source/LICENSE`](benchmark/sources/models/XR-1/source/LICENSE)), `π0.5 / OpenPI`, `NVIDIA Isaac-GR00T`, `FastWAM`, `Xiaomi-Robotics-1`, `StarVLA`, and `OpenWAM` ([`portable/native/sources/`](portable/native/sources/) and [`policies/`](policies/)).
- **Simulation & Whole-Body Control**: Components adapted from or interoperating with `MuJoCo`, `NVIDIA Isaac Sim`, `robosuite`, `RoboCasa`, `HumanoidBench`, `NVIDIA GEAR-SONIC`, `GR00T-WholeBodyControl`, `SIMPLE`, `DexTaG`, `Unitree` robot descriptions, and `Wuji Hand` assets retain their respective upstream licenses (see [`third_party/audits/robot-20261206/README.md`](third_party/audits/robot-20261206/README.md)).
- **XR-1 H01/01 Turnkey Reproduction**: [`portable/xr1_h01/`](portable/xr1_h01/) packages the verified runtime scripts, configuration, and provenance ([`portable/xr1_h01/source-provenance.json`](portable/xr1_h01/source-provenance.json)) while preserving upstream file headers and licenses. NVIDIA Isaac Sim is installed separately by users under NVIDIA's terms.

## 3. External Model & Controller Weights

This repository **does not redistribute** third-party pretrained foundation checkpoints, fine-tuned baseline weights, or proprietary controller weights. Users obtain upstream weights directly from official model repositories under their respective terms; see [`benchmark/docs/weights.md`](benchmark/docs/weights.md), [`portable/psi0/weights/README.md`](portable/psi0/weights/README.md), and [`resources/controller-acquisition.json`](resources/controller-acquisition.json).

## 4. Python Wheels & Build Dependencies

- **Psi0 CPU Conversion & GPU Environment**: Wheel manifests and checksums are recorded in [`portable/psi0/wheels-manifest.json`](portable/psi0/wheels-manifest.json), [`portable/psi0/gpu/wheel-origins.json`](portable/psi0/gpu/wheel-origins.json), and [`portable/psi0/gpu/wheels-manifest.json`](portable/psi0/gpu/wheels-manifest.json). Source-built wheel notices (`LeRobot 0.3.3` Apache-2.0, `evdev 1.6.1` BSD, `ANTLR4 Python runtime 4.9.3` BSD, and `PyAV 16.0.1` BSD-3-Clause plus bundled library notices) and build dependency licenses are preserved in [`portable/psi0/dependency-build/licenses/`](portable/psi0/dependency-build/licenses/).
- **PyOpenGL 3.1.10**: Upstream `PyOpenGL`, `freeglut`, and `GLE` license texts from the pinned PyPI source distribution are preserved in [`third_party/pyopengl-3.1.10/`](third_party/pyopengl-3.1.10/).

## 5. Scene Assets, Retail Props, and Office Chair Attribution

- **Scene & Retail Asset Audits**: Component-level attributions for NVIDIA SimReady props, Intrinsic IPD industrial meshes, ReplicaCAD, RoboCasa, Hunyuan3D, and CC0 surface textures (including historical CC0 archival records for ShareTextures `Limestone 1`) are documented in [`third_party/audits/retail-20261206/README.md`](third_party/audits/retail-20261206/README.md), [`docs/asset-license-review/CHAIR-FLOOR-UPDATE.md`](docs/asset-license-review/CHAIR-FLOOR-UPDATE.md), and [`docs/asset-license-review/CHAIR-FLOOR-STATUS.json`](docs/asset-license-review/CHAIR-FLOOR-STATUS.json).
- **Wilkhahn AT Office Chair**: The ergonomic office chair used in Office scene tasks originates from the official Wilkhahn AT (range 187) CAD archive (`Wilkhahn-187-AT-task-chair-3DS.zip`). It is not covered by the repository MIT License; see [`docs/asset-license-review/OFFICE-CHAIR-ACQUISITION.md`](docs/asset-license-review/OFFICE-CHAIR-ACQUISITION.md) and [`resources/office-chair-external-dependency.json`](resources/office-chair-external-dependency.json) for acquisition and usage boundaries.

## 6. Restored training and inference sources

The Conda interfaces restore the original XR1/Psi0 Wuji and post-DiT snapshots,
native-v4 GR00T/OpenPI/FastWAM/Xiaomi training dependencies, and Real software
sources. Their original file identities, headers, upstream notices and local
modifications are recorded in the corresponding `provenance.json` and
`NOTICE.md` files. Original `hold_third_party_source` dispositions remain
historical records; current source-attribution review is recorded separately in
[`resources/restored-source-notice-review.json`](resources/restored-source-notice-review.json).

XR1, Psi0, GR00T and OpenPI source components retain their Apache-2.0 terms;
OpenPI's separate Gemma notice is retained. FastWAM retains its MIT notice.
The archived Xiaomi snapshot's README declares Apache-2.0 but lacks a root
license file, so an additional unmodified copy of the
[official Xiaomi license at commit 0dd7aef](https://github.com/XiaomiRobotics/Xiaomi-Robotics-1/blob/0dd7aef8dc87296246aae812a1f59ccb708e5546/LICENSE)
is supplied in [`third_party/restored-source-notices/`](third_party/restored-source-notices/).
This license evidence does not assert that the archived model implementation
matches that newer upstream commit. HumanoidDojo adapters retain the root MIT
terms. The original target repository's GuoErXing MIT attribution is also
preserved in that notice directory. No model weights, datasets, vendor SDKs or
scene payloads are added by these source restorations.

The separately prepared native-v4 Xiaomi FusedAdam artifact preserves its exact
original binary, corresponding DeepSpeed source, and DeepSpeed/PyTorch/NVIDIA
Apex notices. Its build identity and included notices are enumerated in
[`native-v4-extension-lock.json`](environments/conda/XiaomiXR1/native-v4-extension-lock.json).
It is a project-derived artifact, not an official upstream binary release.
