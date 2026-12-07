"""Compatibility entry point for the current six deep sources / shared receiver.

The previous six-receiver layout is historical. Keep existing validation commands
useful by forwarding them to the active original-style deep-bin checks.
"""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).with_name('validate_factory_deep_bins_20261121.py')),
               run_name='__main__')
