# Standalone Candidate Verification Guide

To verify a standalone repository checkout or candidate archive offline using only Python's standard library:

```bash
/usr/bin/python3 -I -B tools/check_candidate.py
```

`tools/check_candidate.py` verifies every tracked file in the checkout against `release/FILES.json` (`path`, `bytes`, and `sha256`) and rejects unexpected in-tree output files. Keep all virtual environments, downloaded datasets, scenes, and run outputs outside the repository root.

For CLI installation and CPU contract checks, see [`INSTALL.md`](INSTALL.md), [`QUICKSTART.md`](QUICKSTART.md), and [`PSI0-QUICKSTART.md`](PSI0-QUICKSTART.md). For module layout, runtime scope, and licensing boundaries, see [`MODULES.md`](../MODULES.md), [`CURRENT-SCOPE.md`](CURRENT-SCOPE.md), [`SUPPORT.md`](SUPPORT.md), [`PATH-BOUNDARIES.md`](PATH-BOUNDARIES.md), and [`LICENSE-REVIEW.md`](LICENSE-REVIEW.md).
