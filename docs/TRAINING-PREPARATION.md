# Psi0 Isolated Training Preparation

This workflow prepares and verifies the pinned `Psi0` source tree, custom-built wheels, GPU wheelhouse manifest, and training inputs without modifying the repository or running GPU training. Replace `/absolute/...` placeholders with fresh absolute paths outside the repository.

## 1. Reconstruct Pinned Psi0 Source

```bash
/absolute/workspace/cli-env/bin/python -I -B -m humanoiddojo.cli   --repo /absolute/HumanoidDojo-Benchmark training-source fetch   --output /absolute/workspace/psi0-source

/absolute/workspace/cli-env/bin/python -I -B -m humanoiddojo.cli   --repo /absolute/HumanoidDojo-Benchmark training-source verify   --output /absolute/workspace/psi0-source
```

This streams the pinned upstream commit (`4f3720d45e102b36d7c3e9465ab8062274170518`), materializes the 1,036 manifest-listed source files plus 8 local adapter overlays, and verifies every file's SHA-256 checksum.

## 2. Build Source-Compiled Dependencies Offline

```bash
/absolute/workspace/cli-env/bin/python -I -B -m humanoiddojo.cli   --repo /absolute/HumanoidDojo-Benchmark training-deps fetch   --output /absolute/workspace/build-inputs

docker --context default pull python@sha256:6336fe3c7208be86d29f1fda369fd348790ecf7bdc7359f9b1cdb4eea53052a7

/absolute/workspace/cli-env/bin/python -I -B -m humanoiddojo.cli   --repo /absolute/HumanoidDojo-Benchmark training-deps build   --inputs /absolute/workspace/build-inputs   --output /absolute/workspace/built-dependencies
```

Wheel compilation runs inside an offline, CPU-only container with read-only inputs; see `portable/psi0/dependency-build/README.md`.

## 3. Check or Populate the GPU Wheelhouse

```bash
/absolute/workspace/cli-env/bin/python -I -B -m humanoiddojo.cli   --repo /absolute/HumanoidDojo-Benchmark training-wheelhouse   --built-wheels /absolute/workspace/built-dependencies/wheels   --output /absolute/workspace/gpu-bundle --check-only
```

Omit `--check-only` to download the full ~3.82 GB GPU wheelhouse verified against `portable/psi0/gpu/wheels-manifest.json`.

## 4. Preflight Training Inputs

```bash
/absolute/workspace/cli-env/bin/python -I -B -m humanoiddojo.cli   --repo /absolute/HumanoidDojo-Benchmark training-preflight   --sources /absolute/workspace/psi0-source   --view /absolute/workspace/converted-view   --built-wheels /absolute/workspace/built-dependencies/wheels   --steps 50
```

Supply `--wheelhouse`, `--foundation`, and `--clip` once downloaded according to [`portable/psi0/weights/README.md`](../portable/psi0/weights/README.md). Standard benchmark training uses 40,000 steps across all 50 demonstrations per task.
