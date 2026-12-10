#!/usr/bin/env python3
"""Repository entry point for the extensible evaluation launcher."""
from pathlib import Path
import runpy

if __name__ == '__main__':
    runpy.run_path(str(Path(__file__).resolve().parent / 'portable/evaluation/evaluate.py'), run_name='__main__')
