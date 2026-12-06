"""Use the derived wheelhouse builder with explicit --built-wheels and --output."""
from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).resolve().parents[1] / 'dependency-build/prepare_wheelhouse.py'), run_name='__main__')
