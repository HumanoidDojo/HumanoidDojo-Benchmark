# HumanoidDojo Five-Finger CPU Scene and Tactile Bundle

This bundle provides independent scene loading, fixed-state restoration, and tactile sampling for S01-S04. It contains four original MJB models, four XML models with relative asset references, 80 NPZ initial-state slots, case metadata, referenced assets, eight Dataset.v4 tactile contracts, native hand layouts, and contact-depth sampling code.

The public archive excludes SONIC weights and offline Python wheels. Their provenance remains recorded separately. It is a CPU asset package, not a complete training interface, closed-loop policy evaluation, Isaac renderer, or unified scoring service. SONIC is not executed by the CPU verification routine.

## Runtime and verification

The original isolated verification environment uses Linux x86_64, Docker, Python 3.12, and MuJoCo 3.3.1. Its host launcher requires Python 3.10 or newer. Allow at least 8 GB of available RAM and sufficient disk space for assets, runtime dependencies, and temporary installation files. CPU verification does not require a GPU.

The pinned base image is:

```bash
docker pull python@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
```

The following command belongs to the fully assembled offline runtime:

```bash
/usr/bin/python3 -I -B validate.py --output /path/to/output
```

It is not an out-of-the-box installation command for this stripped public archive. `bootstrap.py` still installs from `runtime/wheels` with `--no-index`. Those wheels must be provisioned separately, and the assembled runtime needs a matching active manifest. `runtime/requirements.lock.txt` lists the external Python dependencies. This maintenance update repairs the public file manifest; it does not convert the offline bootstrap into an online installer.

The output directory must be new and outside the bundle. The assembled container uses `--pull never`, no network, a read-only root and bundle, and a separate output directory. Original datasets, HOME, SSH credentials, host Python environments, and GPUs are not mounted. Missing original machine paths do not trigger fallback reads.

Inspect `verification.json`, `exit.json`, and `container.log`. A successful verification requires exit code 0 and report status `passed`. The active file inventory must match `manifests/files.json`; unexpected files, missing files, symlinks, and checksum failures are rejected.

## Verification coverage

1. Verify file integrity and the dependencies of the assembled environment.
2. Load S01-S04 from both MJB and relative-path XML.
3. Restore 20 slots per task in both formats, for 160 restorations; check dimensions, finite values, and `mj_forward`.
4. Compare integration state, joint/control arrays, geometry poses, and tactile outputs between XML and MJB.
5. Check tactile shape `[2,1,24,32]`, float32 storage, finite values, range `[0,1]`, valid pixels, repeatability, and absence of physics-state mutation during sampling.
6. Inject controlled synthetic contacts on the native hand layout to test positive depth inside the contact margin, zero response without overlap, and self-contact exclusion. These boundary tests are not real manipulation-trajectory tests.

Verification does not establish task success rates, reachability, rendering quality, or scoring equivalence, and does not execute a policy rollout.

## Tasks, initial states, and API

| ID | Native ID | Task | Initial-state slots |
|---|---|---|---:|
| S01 | ODEN | Transfer the designated oden skewer into a paper tube | 20 |
| S02 | S02 | Transfer a sausage skewer into a tray | 20 |
| S03 | S03 | Sweep a paper ball into a dustpan | 20 |
| S04 | COFFEE | Transfer a sugar cube into a coffee cup and release it | 20 |

The S03 native ID is S03. Exact prompts, paths, seeds, and state hashes are in `manifests/tasks.json`. These task IDs are separate from full40. Slots are repeated evaluation starts, not necessarily distinct randomized states: the current S01 slots contain 12 unique array payloads, while S02, S03, and S04 each contain one unique payload repeated across 20 slots.

`python/fivefinger.py` exposes `load_model(task, format)`, `restore(model, data, task, trial)`, and `tactile_sensor(model, data, task, rate)`. Trial indices are 0-19; rates are 30 or 50. Restoration applies both the NPZ `model.*` arrays and the complete integration state; assigning only qpos/qvel is insufficient. Physics uses a 0.001 s timestep.

## Tactile definition

Tactile values represent effective overlap depth within the simulated contact envelope: `max(0, contact.includemargin - contact.dist)`. Contributions are aggregated on the native surface chart, clipped at 0.015 m, and normalized once. They are not calibrated pressure or force and are distinct from display-only `force_proxy_N` values. Both hands flatten to 1536 values, with 431 valid pixels per hand.

The eight contracts retain their original bytes, including the unset `native_layout_sha256` field. `manifests/tactile-binding.json` separately binds contracts, layout, URDF, and sampling-code hashes. Dataset.v4 is unchanged.

## Versions and provenance

`manifests/version.json` records runtime versions. `manifests/source-lock.json` preserves original-source hashes and delivered-file hashes. `manifests/path-migration.json` documents XML file-reference changes and case initial-state path changes. MJB models, NPZ states, textures, meshes, tactile code, and contracts are unchanged by the manifest and English-documentation updates.

See `THIRD_PARTY.md` for component provenance. The active manifest describes files actually distributed; removed dependencies remain historical or external records.
