#!/usr/bin/env bash
set -euo pipefail
exec python -I -B /repo/portable/psi0/train_entry.py train "$@"
