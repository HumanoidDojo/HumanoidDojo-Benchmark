# CPU Quickstart and Contract Verification

This workflow runs containerized CPU-only verification of the 40 `HumanoidDojo-Main` tasks (129 stages), 800 frozen initial states, task-ID numbering mappings, scene materialization, and synthetic stage-scoring contracts without requiring a GPU or external model weights.

## 1. Clone with Git LFS

Requires Linux x86-64, Python 3.10+, Git, Git LFS, and Docker daemon access (reserve at least 5 GB free disk space outside Docker image storage):

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/HumanoidDojo/HumanoidDojo-Benchmark.git
cd HumanoidDojo-Benchmark
git lfs install --local
git lfs pull origin main
git lfs fsck
```

> Source ZIP archives downloaded from GitHub do not include Git LFS objects; use `git clone` + `git lfs pull`.

## 2. Run Containerized CPU Verification

Pull the digest-pinned CPU runtime image and specify a fresh output directory outside the repository:

```bash
docker --context default pull "$(cat benchmark/runtime/image.txt)"
/usr/bin/python3 -I -B tools/accept_cpu.py --output /srv/dojo-runs/cpu-001
```

All 16 scoring dependency wheels are installed offline inside an ephemeral, non-root, `--network=none` container with `--no-index --require-hashes`. Host Python environments are never modified.

## 3. Seven Verification Stages

| Stage | Verification Scope | Output Artifact |
| :--- | :--- | :--- |
| `core` | Sealed file checksums, offline wheel installation, scoring branches | `core/verification.json` |
| `numbering` | 40-task / 129-stage mapping, 240 synthetic score checks, invalid-input rejection | `numbering/numbering-verification.json` |
| `scenes` | 40 compiled MuJoCo models, 800 initial-state shapes/finiteness, step-0 forward kinematics | `scenes/scene-verification.json` |
| `data` | Synthetic episode metadata numbering translation | `data/dataset.public.jsonl` |
| `scene-index` | Canonical task ID to scene archive index resolution | `scene-index/scenes-resolved.json` |
| `scene-materialize` | Stream extraction and SHA-256 check of `R01` trial 0 model and initial state | `scene-materialize/scene-assets/` |
| `score` | Stage-wise scoring over synthetic physical observations | `score/scores.jsonl` |

Overall status is written to `acceptance.json` (`"status": "passed"` when all seven stages succeed). Individual entrypoints are also documented in [`benchmark/README.md`](../benchmark/README.md), and real sample conversion is covered in [`PSI0-QUICKSTART.md`](PSI0-QUICKSTART.md).
