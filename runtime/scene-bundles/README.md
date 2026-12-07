# Scene runtime source

These files were moved from versioned HF scene archives without changing their
algorithm or configuration bytes. Static scene resources remain on HF.

Do not copy a single subdirectory as a complete runnable bundle. Identical files
can share a source across bundles; the canonical mapping is in
`resources/scene-bundles/<bundle>.json`. `tools/assemble_scene_bundle.py` verifies
the code and asset identities, materializes the original runtime paths, and
regenerates installation-specific inventories.

See `docs/SCENE-ASSET-INSTALLATION.md` for installation and dependency handling.
All third-party source files retain their upstream attribution and licenses.
