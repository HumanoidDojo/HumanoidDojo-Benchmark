#!/usr/bin/env bash
set -euo pipefail
XR1_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$XR1_ROOT/../.." && pwd)"
if [[ "${1:-}" == "--watch" || "${1:-}" == "--resume" ]]; then
  exec bash "$XR1_ROOT/train_h01_h08.sh" "$@"
fi
CHECKPOINT="$PROJECT_ROOT/alt/XR-1/H01_H08/train40k_batch64_20261123_031410_di-20261106194026-7mt8j/checkpoint-40000"
exec bash "$XR1_ROOT/train_h01_h08.sh" --steps 80000 --resume-from-checkpoint "$CHECKPOINT" "$@"
