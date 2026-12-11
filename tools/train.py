"""Run one of six native Conda training adapters on an existing Main task dataset."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    raise SystemExit(subprocess.call([sys.executable, '-B',
        str(ROOT / 'portable/conda_training/run.py'), *sys.argv[1:]]))
