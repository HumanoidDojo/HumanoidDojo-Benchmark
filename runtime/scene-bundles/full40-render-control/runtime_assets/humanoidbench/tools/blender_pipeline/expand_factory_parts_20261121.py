"""Compatibility entry point for the current wide/shallow real-CAD design.

Six physical part bins remain; only I11--I13 (new types 04--06) are added tasks,
and all three share the single receiving bin F32_bin on the original-size cart.
"""
from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).with_name('deepen_factory_original_bins_20261121.py')), run_name='__main__')
