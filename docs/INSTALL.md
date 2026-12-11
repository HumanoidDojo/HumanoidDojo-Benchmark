# Source CLI and CPU Contract Tests

Use the Conda installation and training steps in the root [README](../README.md).
The old rc7 wheel is no longer shipped with the current source. The lightweight
standard-library CLI can also be called directly from the repository root:

```bash
python3 -I -B -c "import sys; sys.path.insert(0, 'src'); from humanoiddojo.cli import main; raise SystemExit(main())" --repo "$PWD" --help
```

`release/BUILD.json` and `validation/rc7-installation.json` retain historical rc7
build/install evidence. They do not describe a bundled wheel or certify the
current training and evaluation changes.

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

Current native conversion and training use the selected model's Conda
interpreter. The older container comparison described in
[`PSI0-QUICKSTART.md`](PSI0-QUICKSTART.md) remains historical reference material.
