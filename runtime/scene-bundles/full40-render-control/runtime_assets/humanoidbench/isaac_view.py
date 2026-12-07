"""Compatibility command: native Isaac only; the MuJoCo pose bridge was removed."""
from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).with_name("isaac_native_view.py")),run_name="__main__")
