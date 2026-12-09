# CLI Installation and CPU Contract Tests

Create a virtual environment **outside** the repository checkout and install the prebuilt zero-dependency wheel offline:

```bash
python3 -m venv /path/to/workspace/cli-env
/path/to/workspace/cli-env/bin/python -I -m pip install --no-index --no-deps ./dist/humanoiddojo-0.1.0rc7-py3-none-any.whl
```

Run the standard-library integrity and boundary regression suite from the repository root:

```bash
python3 -I -B tools/check_candidate.py
python3 -I -B tools/test_dataset.py
python3 -I -B tests/test_methods_cli.py
python3 -I -B tests/test_conversion_boundaries.py
python3 -I -B tests/test_resource_manifest_audit.py
python3 -I -B tests/test_scene_bundle_split.py
python3 -I -B tests/test_full40_phase_scoring.py
```

Containerized `Psi0` sample conversion (`tests/test_conversion_semantics.py`) runs inside the isolated conversion container described in [`PSI0-QUICKSTART.md`](PSI0-QUICKSTART.md).
