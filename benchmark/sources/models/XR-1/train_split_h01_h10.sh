#!/usr/bin/env bash
set -euo pipefail
XR1_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$XR1_ROOT/.venv/bin/python" -B "$XR1_ROOT/xr1_split_training.py" "$@"
