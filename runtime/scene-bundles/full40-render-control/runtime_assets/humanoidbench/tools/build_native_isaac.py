"""Compatibility command: build native physics from Blender authoring manifest."""
from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).parent/"blender_pipeline/build_native.py"),run_name="__main__")
