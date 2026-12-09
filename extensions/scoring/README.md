# HumanoidDojo Unified 44-Task & Five-Finger Stage Scoring Package

Provides the containerized offline CPU stage-scoring CLI (`score.py`) and live per-physics-step Python API (`python/scoring.py`) across both `full40` (40 `Main` tasks, 129 stages) and `fivefinger` (`S01–S04`, 12 stages):

- **`full40`**: Evaluates physical observer logs (`observations.jsonl`) using canonical `user-reordered-20261128-v2` task numbering (`vendor/full40/manifests/task-numbering.json`).
- **`fivefinger`**: Evaluates `S01–S04` (`s01-s04-stage-only-image-20261203`, runtime IDs `S01→ODEN`, `S02→S02`, `S03→S03`, `S04→COFFEE`) with stage weights `100 * d * k / sum(d * k)` and lossless MuJoCo 3.3.1 step snapshots (`physics-*.bin.zst`).

## 1. Container Setup

Pull the pinned Docker image once (`runtime/requirements.lock` pins Python 3.12, MuJoCo 3.3.1, NumPy 2.2.5, SciPy 1.15.3, and `zstandard 0.25.0` across 11 bundled wheels):

```bash
docker pull "$(cat runtime/image.txt)"
```

All subsequent invocations run offline (`--pull never --network none`) with read-only mounts and ephemeral `/tmp/packages` wheel installation.

## 2. Offline Scoring CLI

```bash
python3 -I -B score.py --suite fivefinger   --input /your/local/rollout --task S02 --trial 0   --checkpoint Psi0_D_08_newS01_r03 --output /your/new/results

python3 -I -B score.py --suite full40   --input /your/local/observer-events --output /your/new/full40-results
```

Expected `fivefinger` rollout directory layout:

```text
rollout/
  outcome.json
  outcome_binding.json
  trajectory/
    manifest.json
    model.mjb
    physics-*.bin.zst
```

Outputs `score.json` (`fivefinger`) or `scores.jsonl` (`full40`) alongside `launch.json`, `exit.json`, `container.log`, and `verification.json`.

## 3. Live Per-Step Python API

`python/scoring.py:create_live(task, model, data, output_dir, max_control_steps=9000)` returns a `StageRuntime` instance: call `start()` after initializing the frozen scene and initial state, invoke `capture_step()` immediately after every `mujoco.mj_step`, and call `finalize()` when `finished` (or `finish('interrupted')` on external abort).
