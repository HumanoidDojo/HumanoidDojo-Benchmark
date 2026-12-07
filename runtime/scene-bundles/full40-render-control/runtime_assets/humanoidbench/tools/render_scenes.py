"""Convenience wrapper; run after editable installation."""
import sys
from humanoidbench.cli import main
sys.argv[1:1] = ["render"]
raise SystemExit(main())
