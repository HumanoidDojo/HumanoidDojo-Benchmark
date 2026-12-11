#!/usr/bin/env bash
set -euo pipefail
JOB="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
[[ "${PREFLIGHT_VERIFIED:-}" == yes && "${GLOBAL_BATCH_SIZE:-128}" == 128 ]] || exit 2
SDK=/gaozt-test1/guoerxin/guobench/Isaac-GR00T
RUNTIME=/gaozt-test1/guoerxin/guobench/deps/a800_n1.7_20261105
PYTHON=/gaozt-test1/guoerxin/guobench/models/XR-1/.venv/bin/python
export PYTHONPATH="$JOB:$SDK:$SDK/.venv_shared_backup/lib/python3.12/site-packages"
export LD_PRELOAD="$RUNTIME/ffmpeg6/lib/libstdc++.so.6" LD_LIBRARY_PATH="$RUNTIME/ffmpeg6/lib"
export PATH="$RUNTIME/ffmpeg6/bin:$PATH"
export HF_HUB_CACHE=/gaozt-test1/guoerxin/guobench/models/hub
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NCCL_DEBUG=WARN TORCH_NCCL_ASYNC_ERROR_HANDLING=1
cd "$SDK"
if [[ "${2:-}" == "--prepare-data" ]]; then
    exec "$PYTHON" -B "$JOB/extra_models.py" --model "GR00T" --group "$1"
fi
exec "$PYTHON" -B -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 "$JOB/groot_entry.py" --group "$1" --output "$3" --seed "$4"
