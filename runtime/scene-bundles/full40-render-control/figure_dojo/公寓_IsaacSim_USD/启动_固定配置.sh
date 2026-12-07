#!/usr/bin/env bash
set -euo pipefail
export OMNI_KIT_ACCEPT_EULA=YES
export DISPLAY="${DISPLAY:-:1}"
exec /home/wbc/miniconda3/envs/sugar/bin/python -u /home/wbc/figure_dojo/_fixed_render/open_scene.py reference_apartment "$@"
