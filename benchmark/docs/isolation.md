# Container Isolation and Verification Boundaries

`benchmark/isolated.sh` enforces strict runtime isolation whenever executing scoring, scene verification, or numbering checks:

- **Pinned Runtime**: Digest-pinned `Python 3.12.16` base image (`runtime/image.txt`) with `MuJoCo 3.3.1` and 16 SHA-256-locked wheels installed offline into ephemeral tmpfs `/tmp/packages` (`python -I -B`, `pip --no-index --require-hashes`).
- **Hardened Container Flags**: `--network=none`, all Linux capabilities dropped, `no-new-privileges`, read-only root filesystem, non-root `UID:GID`, `8 GB` RAM cap, `4` CPUs, and `256` PID limit.
- **Minimal Mounts**: Only `/bundle` (read-only) and an explicit external `/output` directory (writable) are mounted; `$HOME`, Conda, system `site-packages`, SSH agents, Docker sockets, and GPUs are never exposed.
- **Verification Coverage**: `verify` checks source checksums, wheel imports (`numpy`, `scipy`, `mujoco`, `pandas`, `pyarrow`, `Pillow`, `zstandard`), 40-task stage budgets, 8 scoring branches, and 800 initial-state hashes; `verify-scenes` loads all 40 compiled `.mjb` models, checks finiteness/shapes across all 800 initial-state arrays, and runs `mj_forward` on trial 0 of each task.
