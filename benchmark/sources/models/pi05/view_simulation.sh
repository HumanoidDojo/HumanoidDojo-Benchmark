#!/usr/bin/env bash
set -euo pipefail
PI05_MODEL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PI05_PROJECT_ROOT="$(cd -- "$PI05_MODEL_DIR/../.." && pwd)"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LD_LIBRARY_PATH="$PI05_PROJECT_ROOT/evalue/XR-1/sysroot/usr/lib/x86_64-linux-gnu:$PI05_PROJECT_ROOT/deps/a800_n1.7_20261105/ffmpeg6/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
exec "$PI05_PROJECT_ROOT/evalue/3/.venv-sim/bin/python" -uB "$PI05_MODEL_DIR/evaluation/viewer/simulation_viewer.py" "$@"
