"""Historical command forwarding to current wide/shallow real-CAD validation.

The superseded 36 cm deep boxes and three-piece layout are retired. Existing
validation commands now measure all 42 flat pieces and 24 shared-target drops.
"""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).with_name('validate_factory_wide_real_parts_20261121.py')),
               run_name='__main__')
