import faulthandler,runpy
from pathlib import Path
faulthandler.enable()
faulthandler.dump_traceback_later(90,repeat=True)
runpy.run_path(str(Path(__file__).parent/"train_tactile.py"),run_name="__main__")
