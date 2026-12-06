"""Filesystem bindings shared by the main trainer and spawned data workers."""
import importlib.util
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO/'benchmark/sources/models/Psi0'
JOB_DIR = REPO/'benchmark/sources/training/apartment_v3_7models_20261130'
PYTHON = Path(sys.executable)

# Only pure I/O/format helpers are reused. Server discovery and job launch helpers are not exported.
_spec = importlib.util.spec_from_file_location('_archived_psi0_helpers', JOB_DIR/'common.py')
_helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helpers)
now = _helpers.now
read_json = _helpers.read_json
write_json = _helpers.write_json
sha256 = _helpers.sha256
tensor_header = _helpers.tensor_header


def plan():
    recipe = json.loads((REPO/'benchmark/recipes/apartment_v3_7models_20261130.json').read_text())
    recipe['models']['Psi0'].update(prefetch_factor=2, qwen_grid_cache=True)
    return recipe
