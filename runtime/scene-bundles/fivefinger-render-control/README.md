# HumanoidDojo Rendering and Control Supplement

This supplement provides SONIC/Wuji control interfaces, GPU scene previews, original-training USD camera-rendering entries, and resource checks for S01-S04. It works with the separate five-finger CPU scene bundle. Original datasets, physics models, initial states, and scoring packages are not changed by the rendering fixes.

## Interfaces and scope

- Physics uses the CPU bundle's four MJB models and 80 initial-state slots. The bounded control smoke test uses trial 0 for each task; this does not validate control over all 80 slots.
- `python/control_runtime.py` exposes `environment(task, trial)`, `state72(env, adapter)`, and `control_step(env, adapter, controller, action104)`. See `control-interface.json` for channel order, units, and slices. State has 72 values. Actions contain a 64-value SONIC latent followed by 40 Wuji joint-position targets, 20 per hand. The 29 body channels use the original deployment encoder/decoder and adapter, with source torque and joint-position limits.
- Control runs at 50 Hz, with twenty 1 ms physics steps per action. Initialization restores the frozen state; qpos/qvel are not rewritten afterward to hold balance. No physical robot, DDS, socket, or external policy service is connected by this interface.
- The bounded test comprises two seconds of standing hold and one second of small finger motion. It does not execute Psi0/XR-1, report formal task success, or collect formal policy-evaluation trajectories.
- MuJoCo/EGL previews provide ego and robot views and require NVIDIA as the actual OpenGL vendor. They do not prove pixel equivalence with training RGB.
- Isaac mode uses `Right80_Portable/Open_MovingCamera.usdc`, the 30/50 Hz task profiles, original camera mounts, and the accepted sugar-opacity correction. Poses and rendering overrides are applied only to the USD session layer. Three frozen states per task and two profiles produce six images; this is not a continuous 30/50 fps benchmark.

## Runtime dependencies

The assembled runtime requires Linux x86_64, Docker, NVIDIA drivers, and NVIDIA Container Toolkit. Host launchers use the standard library; runtime dependencies come from explicitly provisioned environments and scene mounts. Drivers are injected by Container Toolkit. Host Python, virtual environments, HOME, and original server directories are not runtime mounts.

The reference control environment uses Python 3.11, MuJoCo 3.3.1, NumPy 1.26.0, SciPy 1.15.3, and ONNX Runtime 1.21.0. Historical dependency hashes are in `runtime/requirements.lock`, and the base image is pinned by `runtime/base-image.txt`. EGL/Vulkan ICD settings select the injected NVIDIA libraries.

The public archive excludes SONIC weights, offline wheels/debs, the CPU scene package, and a complete installed Isaac environment. These dependencies must be provisioned separately. Historical assembled-runtime build commands are:

```bash
docker pull "$(cat bundle/runtime/base-image.txt)"
python3 -I -B rebuild.py --source bundle --output /your/new/control-install
```

The external rebuild tool validates sources, creates a new installation, and records its image ID and file manifest. It is not included here. For training-view rendering, the assembled workflow also takes `--isaac-runtime /your/isaac-runtime`. The reference Isaac environment uses version 5.1.0 and its extension cache, mounted read-only at `/opt/isaac`; do not mix it with a standalone usd-core inspection environment.

## Running an assembled environment

Always select a new output directory:

```bash
python3 -I -B run.py --mode control \
  --scenes /your/fivefinger_cpu/bundle \
  --output /your/new/control-results --gpu 0

python3 -I -B run.py --mode assets \
  --scenes /your/fivefinger_cpu/bundle \
  --output /your/new/asset-check

python3 -I -B run.py --mode isaac \
  --scenes /your/fivefinger_cpu/bundle \
  --states /your/control-results \
  --isaac-environment /your/install/isaac-environment \
  --output /your/new/training-view-results --gpu 0
```

Containers disable networking and mount the root and inputs read-only. Only output and temporary directories are writable. Startup validates file sizes and SHA-256 hashes; missing dependencies produce errors. Isaac input states are bound to task ID, trial, scene manifest, and state-file hash.

## Assets and provenance

- `sonic/`: observation configuration and body-joint XML; encoder/decoder weights are external dependencies with recorded hashes.
- `python/g1_*` and `python/sonic_policy_backend.py`: adapters and control implementation from the deployment snapshot. Historical class names, source URLs, and commit identifiers remain for provenance.
- `Right80_Portable/`: USD scene and textures. The original dependency inspection recorded eight layers and 187 assets.
- `training_camera_reference/`: eight camera/profile references. Original metadata hashes are retained; unnecessary source episode paths are omitted.
- `visualization/`: reference rendering model and initial pose, with explicit logical asset roots. All four tasks match the names, owning bodies, and geometry parameters of the 109 robot visual geometries.

These checks do not establish full policy-trajectory scoring or task success rates.

## Rendering corrections, 2026-12-07

The default preview and both S02 profiles explicitly set `rtx/translucency/worldEps=0`. Default-preview imaging matches evaluation: RaytracedLighting, ISO 1200, 1/60 s exposure, exposure f/2.8, and -0.65 EV. The observer preview retains its camera, 1280x720 resolution, and 30 Hz timing. Task ego cameras retain 640x480 resolution and their respective 30/50 Hz timing.

Runtime checks enforce renderer mode, refraction epsilon, and global exposure to prevent silent fallback or inherited settings. S02 intentionally corrects the oden-cooker artifact associated with the legacy default epsilon of 1. S01, S03, and S04 task profiles already specified zero and remain unchanged. Lights, geometry, physics, controllers, and original training videos are unchanged by this fix.

A bundle-level README.txt accompanies the root copy so bundle-relative manifests resolve correctly. Active manifests record delivered files. Source locks retain original hashes and distinguish changed delivered bytes; stripped entries are historical provenance only.

## English documentation update

Documentation, descriptive metadata, log messages, and the two README filenames are provided in English. Original CAD product identities are retained as hexadecimal provenance values while their display labels are English. Rendering profiles, physical assets, initial states, and control calculations are unchanged by this language update.
