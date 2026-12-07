"""Historical entry point, now forwarding to the current wide/shallow CAD recipe.

The superseded 36 cm deep-bin and handmade KEY/CROSS/SPOOL design is retired.
"""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).with_name('author_factory_wide_real_parts_20261121.py')),
               run_name='__main__')
