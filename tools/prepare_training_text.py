#!/usr/bin/env python3
"""Explicit FastWAM text encoding; separate from CPU dataset checks and training."""
from pathlib import Path
import subprocess
import sys

if __name__=='__main__':
    script=Path(__file__).resolve().parents[1]/'portable/conda_training/specialized/native_v4/prepare_text.py'
    raise SystemExit(subprocess.call([sys.executable,'-B',str(script),*sys.argv[1:]]))
