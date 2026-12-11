#!/usr/bin/env python3
"""Explicit CPU raw-to-prepared conversion through the original native suite code."""
from pathlib import Path
import subprocess
import sys

if __name__=='__main__':
    script=Path(__file__).resolve().parents[1]/'portable/conda_training/specialized/native_v4/prepare_data.py'
    raise SystemExit(subprocess.call([sys.executable,'-B',str(script),*sys.argv[1:]]))
