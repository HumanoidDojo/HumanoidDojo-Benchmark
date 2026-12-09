# Third-Party License Material Verification

This document summarizes the license and notice verification performed across archived sources, Python wheel manifests, external weight references, and scene asset bundles. See [`THIRD_PARTY.md`](../THIRD_PARTY.md) for top-level licensing rules.

| Category | Verified Materials | Notes |
| :--- | :--- | :--- |
| Archived Model & Sim Sources | 30 upstream license files indexed in [`benchmark/manifests/license-files.json`](../benchmark/manifests/license-files.json) with verified SHA-256 checksums | Original licenses and headers apply per subdirectory |
| Python Wheel Manifests | Wheel metadata and embedded license notices audited across [`portable/psi0/wheels-manifest.json`](../portable/psi0/wheels-manifest.json) and [`portable/psi0/gpu/wheels-manifest.json`](../portable/psi0/gpu/wheels-manifest.json) | Bundled shared libraries inside binary wheels remain governed by their upstream terms |
| `PyOpenGL 3.1.10` | `license.txt`, `freeglut`, and `GLE` notices extracted from the pinned PyPI sdist (`third_party/pyopengl-3.1.10/SOURCES.json`) | Stored in [`third_party/pyopengl-3.1.10/`](../third_party/pyopengl-3.1.10/) |
| Foundation & Fine-Tuned Weights | Checksum and upstream acquisition manifests only; zero weight binaries redistributed in Git | Users download weights directly from official upstream repositories |
| Scene Bundle Notices | 34 upstream license/attribution files preserved in [`third_party/scene-notices/`](../third_party/scene-notices/) and indexed in [`resources/asset-notices.json`](../resources/asset-notices.json) | Covers Unitree, RoboCasa, ReplicaCAD, Hunyuan3D, NVIDIA SimReady, Intrinsic IPD, SIMPLE, DexTaG, robosuite, and GR00T WBC |
