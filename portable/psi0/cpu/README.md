# Psi0 Standalone CPU View Converter

See [`docs/PSI0-QUICKSTART.md`](../../../docs/PSI0-QUICKSTART.md) for end-to-end usage commands.

- `dependencies.json` — Pinned PyPI wheels (`NumPy 2.2.5`, `PyArrow 25.0.1`, `PyAV 16.0.1`), SHA-256 digests, and container image digest.
- `dependencies.py` — Downloads and verifies conversion wheels into a fresh workspace directory without querying host pip caches.
- `run.py` — Launches a `--network=none`, CPU-only, read-only-input container for dataset view conversion.
- `worker.py` — Installs the three verified wheels into ephemeral `/tmp/packages` and invokes `convert.py` without requiring GPU training dependencies.
- `implementation.json` — Byte-level SHA-256 lock of the conversion worker chain.
