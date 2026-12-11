"""Native scoring entry point; delegates to the versioned scoring package."""
from pathlib import Path
import subprocess
import sys

if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    raise SystemExit(subprocess.call([sys.executable, '-I', '-B',
        str(root / 'extensions/scoring/score.py'), *sys.argv[1:]]))
