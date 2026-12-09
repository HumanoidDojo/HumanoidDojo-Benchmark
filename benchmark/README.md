# HumanoidDojo Core 40-Task Specification & Containerized CPU Verifier

This directory freezes the canonical 40-task `HumanoidDojo-Main` numbering (`user-reordered-20261128-v2`, 129 verifiable stages), stage-completion rubric (`phase-completion-v1-20261203`), numbering translation boundary, and offline CPU verification entrypoints. For current top-level CLI usage and closed-loop reproduction, start from the root [`README.md`](../README.md) and [`docs/CURRENT-SCOPE.md`](../docs/CURRENT-SCOPE.md).

**Entrypoints**: [Task Overview (`public/index.html`)](public/index.html) · [40-Task Crosswalk (`public/TASKS.md`)](public/TASKS.md) · [Frozen Numbering Map (`manifests/task-numbering.json`)](manifests/task-numbering.json)

## 1. Offline Container Verification

Run from this `benchmark/` directory after pulling the digest-pinned CPU runtime image:

```bash
docker pull "$(cat runtime/image.txt)"
./isolated.sh verify
./isolated.sh verify-numbering
./isolated.sh verify-scenes
```

All checks run inside `--network=none` containers with read-only `/bundle` mounts and isolated output directories. `verify-numbering` validates all 40 tasks, 129 stages, 800 frozen initial-state hashes, 240 synthetic scoring cases, 120 metadata conversions, and invalid-input rejection.

## 2. Data, Scene, and Scoring Boundary Demos

```bash
mkdir -p ../demo-data ../demo-scene ../demo-score
cp examples/dataset.input.jsonl ../demo-data/
cp examples/scene-request.json ../demo-scene/
cp examples/observations.jsonl ../demo-score/
./isolated.sh data ../demo-data
./isolated.sh scene ../demo-scene
./isolated.sh score ../demo-score
```

| Artifact / Guide | Location |
| :--- | :--- |
| Numbering Migration Protocol | [`docs/numbering.md`](docs/numbering.md) |
| Canonical Task & Stage Registry | [`public/tasks.json`](public/tasks.json) |
| Scene, Seed & Initial-State Index | [`public/scenes.json`](public/scenes.json) |
| Archived Training Recipes & Environments | [`docs/training.md`](docs/training.md), [`docs/installation.md`](docs/installation.md), [`docs/weights.md`](docs/weights.md) |
| Stage Scoring Specification | [`docs/scoring.md`](docs/scoring.md) |
| Container Isolation Boundaries | [`docs/isolation.md`](docs/isolation.md), [`docs/scenes.md`](docs/scenes.md), [`docs/release-readiness.md`](docs/release-readiness.md) |
