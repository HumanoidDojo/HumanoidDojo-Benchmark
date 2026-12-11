# Native Isaac renderer environment

The renderer profile pins **Isaac Sim 5.1.0.0**, **Python 3.11.18**, **NumPy 1.26.0**, MuJoCo 3.3.1 and Pillow 11.3.0. The build frontend is pinned to wheel 0.45.1 because the SDK requires packaging 23.0; newer Conda wheel 0.48 conflicts with that SDK pin. SDK/runtime versions are retained. It is separate from the simulator and each model's training/inference environment. The original renderer uses PathTracing with 640×480 RGB, 16 warmup frames and four RT subframes; installing this environment does not change those settings.

Run from the repository root:

```bash
python tools/setup_evaluation.py isaac --dry-run
python tools/setup_evaluation.py isaac
```

The installer uses the NVIDIA package index in addition to PyPI. The official 5.1 wheel platform is Linux x86_64 / manylinux 2.35 (CPython 3.11), so the host needs glibc 2.35 or later as well as an appropriate NVIDIA RTX GPU, driver and Vulkan/EGL system libraries. A successful pip installation does not establish driver, RTX rendering or task execution acceptance.

The full SDK and extension caches are large. Prefix, pip cache and unpacking temporary files should be placed on a filesystem with sufficient free space. Installer defaults for temporary/cache storage are under the ignored `PROJECT/runs/.cache/evaluation-install/`; existing `TMPDIR` and `PIP_CACHE_DIR` are respected. `--project /large/filesystem/project` selects a separate installation root. Do not point temporary storage at a nearly full root filesystem.

Fresh-prefix installation and frame acceptance measurements are recorded separately from use of an already installed reference renderer. See `portable/evaluation/VALIDATION.md` for the current evidence and remaining limits. These requirements do not contain scene files, robot controller weights or policy checkpoints.


Shared environment installation can be retried with the same `sim`/`isaac` arguments plus `--resume` after a failed download or pip check. It requires this installer's `.dojo-evaluation-owner.json`, the same target, Python, prefix and requirements hash. Conda creation is not repeated; pip installation and validation are retried. Unowned environments and changed profiles are rejected. `--resume --dry-run` is read-only. This flag does not resume a model training checkpoint. Previously installed environments without the ownership marker can be used with their explicit Python path, but are not adopted by this installer; select a new `--project` to reinstall safely.
