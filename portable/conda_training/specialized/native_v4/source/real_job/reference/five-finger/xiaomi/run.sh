#!/usr/bin/env bash
set -euo pipefail
JOB="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME=/gaozt-test1/guoerxin/guobench/models/Xiaomi-Robotics-1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export HF_HOME=/gaozt-test1/projects/xr1_locomanilab/hf
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export WANDB_MODE=disabled MAX_LENGTH=20000 MLP_WORKER_NUM=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_HOME="$RUNTIME/cuda-12.8" TORCH_CUDA_ARCH_LIST='8.0+PTX'
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_EXTENSIONS_DIR="$JOB/torch_extensions" TRITON_CACHE_DIR="$JOB/triton_cache" WANDB_DIR="$JOB"
cd "$JOB"
exec "$RUNTIME/runtime-python" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 "$JOB/train.py"
