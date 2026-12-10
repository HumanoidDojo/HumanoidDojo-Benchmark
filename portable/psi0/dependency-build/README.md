# Reproducible Offline Source Build for Three Psi0 Training Wheels

> Historical wheel-build evidence only. These container commands are not part of the current training installation. Use [Conda Training](../../../docs/CONDA-TRAINING.md) for the supported environment setup.

This supplement fetches pinned upstream source archives and builds byte-reproducible Linux `x86_64` (`CPython 3.11`) wheels offline for **`antlr4-python3-runtime 4.9.3`** (BSD), **`evdev 1.6.1`** (BSD), and **`lerobot 0.3.3`** (Apache-2.0, pinned commit `09929d8057b044b53aecaf5c6d7eb71f99e8beb9`). Upstream license texts are preserved in `licenses/` (`LICENSE-SOURCES.json`).

## 1. Fetch Build Inputs & Compile Wheels Offline

```bash
/usr/bin/python3 -I -B /absolute/HumanoidDojo-Benchmark/portable/psi0/dependency-build/dependencies.py fetch   --output /absolute/workspace/inputs

docker --context default pull   python@sha256:6336fe3c7208be86d29f1fda369fd348790ecf7bdc7359f9b1cdb4eea53052a7

/usr/bin/python3 -I -B /absolute/HumanoidDojo-Benchmark/portable/psi0/dependency-build/dependencies.py build   --inputs /absolute/workspace/inputs   --output /absolute/workspace/build-a
```

`fetch` downloads 8 SHA-256-verified source/build artifacts (`8,440,136` bytes) from `build-inputs.json`. `build` runs with `--network=none`, fixed `SOURCE_DATE_EPOCH`, read-only inputs, and no GPU, outputting `wheels/`, `licenses/`, and `build-receipt.json` matching `derived-wheels.json`.

## 2. Assemble the 138-Wheel GPU Bundle

`gpu-derived-wheels-manifest.json`, `gpu-derived-requirements.lock`, and `gpu-derived-origins.json` combine the 3 locally built wheels with the 135 pinned PyPI/CUDA wheels (~3.82 GB):

```bash
# Dry-run check of built wheels and disk space:
/usr/bin/python3 -I -B /absolute/HumanoidDojo-Benchmark/portable/psi0/dependency-build/prepare_wheelhouse.py   --built-wheels /absolute/workspace/build-a/wheels   --output /absolute/workspace/gpu-bundle --check-only

# Full wheelhouse download (~3.82 GB):
/usr/bin/python3 -I -B /absolute/HumanoidDojo-Benchmark/portable/psi0/dependency-build/prepare_wheelhouse.py   --built-wheels /absolute/workspace/build-a/wheels   --output /absolute/workspace/gpu-bundle
```
