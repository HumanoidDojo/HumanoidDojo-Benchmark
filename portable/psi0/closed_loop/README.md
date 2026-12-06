> rc4 归档资料：下文保留父候选的操作与验收描述，不表示本方法目录具备相同运行能力。请先阅读[当前范围](../../../docs/CURRENT-SCOPE.md)；以根 README 的入口说明为准。

# H01 isolated closed-loop validation

Status: H01 local diagnostic execution and score replay passed. The saved 50-update checkpoint passed three real-observation predictions and a full 180-s H01 episode. The episode timed out with 0/100, execution remained valid, and offline replay reproduced the online result and phase evidence exactly. This is not a formal baseline or an acceptance result for all 40 tasks. See STATUS.json and ../validation/m3/local_h01.json.

Use a task-specific workspace containing `repo/` (frozen benchmark and portable Psi0 source), `checkpoint/`, `weights/`, `clip/`, `data/`, `bridge/`, and a configured `inputs.json`. Copy this directory's bridge into the workspace. Resolve each input path explicitly and verify its delivery manifest before launching. Input scenes and Isaac installation can be mounted read-only from an independently sealed package. Do not point the containers at a host Python environment or original dataset.

The launcher's host process uses only the standard library. Run it with an explicitly chosen system Python and isolated mode. It refuses pre-existing output directories, mounts inputs read-only, disables network access and binds a fixed image ID. The model service and renderer use separate private IPC directories. No Docker socket or host HOME is mounted inside a runtime container.

Example entry points, run from the repository root after preparing the versioned resources and inputs.json:

```sh
/usr/bin/python3 -I -B portable/psi0/closed_loop/launch.py fixture --workspace /absolute/workspace --output runs/fixture
/usr/bin/python3 -I -B portable/psi0/closed_loop/launch.py replay --workspace /absolute/workspace --capture runs/fixture --output runs/fixture-replay
```

After running the existing `portable/psi0/run_inference.py` entry point into `workspace/runs/inference-v1`, use:

```sh
/usr/bin/python3 -I -B portable/psi0/closed_loop/run.py --workspace /absolute/workspace --run-name h01-diagnostic
```

This requires a passed inference receipt bound to the exact checkpoint. It starts the isolated policy and renderer, runs capture, shuts down only its own services, and performs CPU replay. The output name must be new. The controller/renderer images and package inputs must already be installed and verified; this entry does not search host caches or download missing resources. Resource hosting and formal publication are still pending.

The original Psi0 runtime configuration digest is `sha256:e58293f55579039b4890182774bcdccf8a5797df3438a2a4b69e2fb75d17f459`. The locally repacked OCI manifest is `sha256:b2a7632a2e386084ab0b42c5f2d97a944344f8279ebee00d22480d0579df5b6a`. The configuration bytes and all ten uncompressed layer digests were verified unchanged; only the archive/layer compression and manifest format changed. Docker 29's containerd store can report a manifest digest where the earlier environment reported the configuration digest. Both identities must be recorded, not treated as interchangeable strings. The host NVIDIA driver is an explicit hardware dependency.

The controller image additionally needs the locked C++ compiler and zstandard package for the existing lossless native recorder. Build materials, their checksums and the offline Dockerfile are retained in the task workspace; a bare runtime image without these additions is insufficient for this recorder.

See bridge/README.md for timing, observation isolation and replay semantics. Original data, source scenes, initial states and frozen scoring code remain unchanged. Initial-state independence is not fully proven, so formal_denominator remains zero. Publication is manual.

Disk planning must cover both the workspace and Docker's data directory. In this run, the compressed policy layers occupy about 8.27 GB and the unpacked filesystem about 12.8 GB; the Docker store uses about 21.2 GB for this image. The original archive is retained in the external workspace. Do not estimate Docker capacity using only the compressed download size. See the [Docker containerd storage documentation](https://docs.docker.com/engine/storage/containerd/#disk-space-usage).

Historical reference update (2026-12-06): the audited 40,000-step Apartment checkpoint also passed strict local inference, H01 capture and independent score replay. The actual task timed out at 0/100 with valid execution. This is a V3 mixed-task model, not the current V4 baseline. See ../REFERENCE.md and ../validation/m3/historical_h01_40000.json. The original online episode label is retained in raw evidence; a metadata-only correction now derives episode IDs from the checkpoint hash, and a second full CPU replay verified unchanged scores and evidence.

## Explicit external capture replay

The current launcher accepts `replay --capture-path /absolute/sealed/capture` as an alternative to the workspace-relative `--capture`. The external capture is mounted read-only and is never copied into or modified by the output. Scene, initial-state, task and policy identities are checked before replay. A legacy capture missing intrinsic checkpoint hashes requires `--allow-legacy-unbound-capture`; its report explicitly sets `intrinsic_policy_identity_verified: false` and remains diagnostic with formal denominator zero. This option does not authorize claiming a new policy rollout.
