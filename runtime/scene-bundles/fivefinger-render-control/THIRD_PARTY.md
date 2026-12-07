# HumanoidDojo Sources and Runtime Materials

Technical packaging and verification do not constitute redistribution-license review.

- SONIC observation configuration and body-model XML come from the frozen deployment resources. Encoder/decoder ONNX weights are external; their original hashes are retained. They are controller weights, not task-policy weights.
- Wuji/Inspire/SONIC adapters, camera utilities, and auxiliary physics code come from the deployment snapshot. Historical source names, URLs, and commit identifiers remain. Project entries and documentation use HumanoidDojo.
- USD, textures, and the rendering reference model come from the five-finger training-rendering package. The reference MJCF changes only asset lookup. Maintainers must confirm material provenance and distribution rights; technical validation is not license approval.
- CPU/GPU dependencies use pinned base images and external Python/system packages. Preserve component license information when provisioning the runtime. Do not apply one component's license to the entire project.
- Isaac Sim 5.1 is distributed by NVIDIA under its applicable terms. See the [official Python installation instructions](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html). Its wheels and extension cache are separate runtime materials, not original project code.
- NVIDIA drivers come from the host GPU environment through Container Toolkit. Runtime checks record the actual driver and renderer; host Python and original data directories are not mounted.

Private build-provenance snapshots are outside this archive. Consult the repository-level third-party notices for release attribution and component-specific limitations.
