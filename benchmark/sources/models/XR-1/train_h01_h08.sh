#!/usr/bin/env bash
set -euo pipefail
XR1_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$XR1_ROOT/train_h01.sh" --dataset h01-h08 --global-batch-size 64 --per-gpu-batch-size 8 "$@"
