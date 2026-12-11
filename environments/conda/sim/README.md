# Verified native simulation environment

This profile uses **CPython 3.11.18**, MuJoCo 3.3.1, NumPy 2.2.5, and the original CPU ONNX Runtime **1.32.0 build fab30a4**. That ONNX Runtime build is cp311-only and was not found as a downloadable upstream wheel. Python 3.12 cannot load its native module. The legacy Docker dependency file remains unchanged and is a separate historical profile.

The project-derived distribution artifact preserves every retained original Python/native-library/license file. It regenerates wheel containers, RECORD and explicit provenance only. These are **not official upstream wheels**. ONNX Runtime's original LICENSE and ThirdPartyNotices.txt are included. The complete package inventories and individual license files are listed in the artifact's manifest.

Artifact: `humanoiddojo-sim-cp311-linux-x86_64-v1.zip` (107,907,818 bytes).
SHA-256: `be670fb3dde4a01e1bdb08ad030565d7d189f02ccd96c1fbf11ac785498475b6`.
Publication status and release URL are recorded in [runtime-lock.json](runtime-lock.json). If its release URL is absent, the artifact is prepared locally but has not been published; a clean checkout alone cannot install this private build. Do not replace it with ONNX Runtime 1.23, 1.31, or another build.

After obtaining the exact artifact, run from the repository root:

```bash
python tools/setup_evaluation.py sim --dry-run \
  --sim-runtime /absolute/path/humanoiddojo-sim-cp311-linux-x86_64-v1.zip
python tools/setup_evaluation.py sim \
  --sim-runtime /absolute/path/humanoiddojo-sim-cp311-linux-x86_64-v1.zip
```

`--sim-runtime` also accepts the extracted `derived-sim-cp311-v1` directory. The installer checks the ZIP, manifest, requirement list and all 17 wheels before creating the Conda environment. The pip installation is always offline with `--no-index --require-hashes`; Conda may still download Python/system packages unless `--offline` is supplied and those packages are already cached. After installation, it checks all 6,211 retained files and the ONNX Runtime build identity. A missing or modified artifact fails explicitly before environment creation.

A fresh Conda Python 3.11.18 installation passed dependency checks, retained all 6,211 payload file hashes, and reproduced the original 1,000-step SONIC preparation with byte-identical qpos, qvel, controls, time and decoder output. This establishes installation and controller compatibility only. RTX rendering, model inference, full task execution and task success require separate acceptance runs.

The artifact is Linux x86_64 / glibc 2.28 or later. GPU drivers, EGL/Vulkan, FFmpeg and other host dependencies remain separately installed. It contains no model checkpoint or scene asset.


Shared environment installation can be retried with the same `sim`/`isaac` arguments plus `--resume` after a failed download or pip check. It requires this installer's `.dojo-evaluation-owner.json`, the same target, Python, prefix and requirements hash. Conda creation is not repeated; pip installation and validation are retried. Unowned environments and changed profiles are rejected. `--resume --dry-run` is read-only. This flag does not resume a model training checkpoint. Previously installed environments without the ownership marker can be used with their explicit Python path, but are not adopted by this installer; select a new `--project` to reinstall safely.
