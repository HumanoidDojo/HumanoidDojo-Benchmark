#!/usr/bin/env bash
set -euo pipefail
XR1_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
exec "$XR1_ROOT/.venv/bin/python" -B "$XR1_ROOT/office_training.py" "$@"
