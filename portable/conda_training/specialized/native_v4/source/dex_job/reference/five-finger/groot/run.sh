#!/usr/bin/env bash
set -euo pipefail
J="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
B=/gaozt-test1/guoerxin/guobench
OLD="$B/jobs/oden_wuji104_newstore50_groot17_40k_20261129_8gpu"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export PYTHONPATH="$J:$OLD:$OLD/code:$B/Isaac-GR00T/.venv_shared_backup/lib/python3.12/site-packages"
export LD_PRELOAD="$B/deps/a800_n1.7_20261105/ffmpeg6/lib/libstdc++.so.6"
export LD_LIBRARY_PATH="$B/deps/a800_n1.7_20261105/ffmpeg6/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_CACHE="$B/models/hub" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false NO_ALBUMENTATIONS_UPDATE=1 WANDB_MODE=disabled
export XDG_CACHE_HOME="$J/cache" HF_DATASETS_CACHE="$J/cache/datasets" TMPDIR="$J/tmp"
export TORCH_EXTENSIONS_DIR="$J/cache/torch_extensions" TRITON_CACHE_DIR="$J/cache/triton"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
cd "$J"
exec /root/miniconda3/bin/python3.12 "$J/diagnostic_entry.py"
