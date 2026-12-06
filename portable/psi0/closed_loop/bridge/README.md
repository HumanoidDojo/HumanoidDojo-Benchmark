> rc4 归档资料：下文保留父候选的操作与验收描述，不表示本方法目录具备相同运行能力。请先阅读[当前范围](../../../../docs/CURRENT-SCOPE.md)；以根 README 的入口说明为准。

# H01 diagnostic bridge

This bridge uses the frozen full40 scene and trial 0 initial state, a saved 50-update Psi0 checkpoint, and phase-completion-v1-20261203. It is a pipeline diagnostic, not a formal baseline result.

The host launcher requires an explicit workspace and inputs.json. Runtime containers use pinned images, no network, a read-only root and read-only input mounts. They do not mount host HOME, Python environments or original datasets. The policy service only receives RGB, the 43 contract joints, instruction and an explicit uint32 seed. Render and policy packets use separate task-private directories. CUDA uses the host NVIDIA driver as a recorded hardware dependency.

Physics runs at 500 Hz and the controller at 50 Hz. A 30 Hz, 30-action policy chunk is adapted by zero-order hold, executing 10 controller ticks before replanning. Two seconds of standing preparation precede scoring. The H01 scoring deadline is 180 simulated seconds. Every physical step is captured losslessly, including preparation. Simulation time does not advance during rendering or policy inference.

The replay process uses the frozen scorer and native MuJoCo snapshots without requiring a policy or Isaac. It verifies chunk hashes, contiguous step counts, native restoration at the initial state and scoring boundary, and identical scoring version, thresholds, rubric, phase results/evidence, terminal state, elapsed simulation time and official score. Task success and pipeline validity are reported separately.

The camera metadata shipped under benchmark/sources/scoring-supplemental is explicitly rebound to the archived scoring importer. The native snapshot helper is compiled only into the current output directory using the locked container compiler. No archived Python source, scene, robot geometry, initial state or original dataset is rewritten.

Main files: physics.py, policy_service.py, renderer_service.py and ipc.py. The renderer is derived from the frozen full40 renderer; camera geometry, render profiles, body synchronization and zero PhysX stepping remain unchanged. Each launch freezes a separate bridge source version and records its hashes.

The initial-state independence claim is not fully proven; formal_denominator remains zero. The complete H01 policy run must pass before this bridge is recorded as accepted.
