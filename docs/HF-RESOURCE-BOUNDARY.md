# HF resource inventory and code boundary

The inventory was rebuilt from verified archive bytes, rather than copied from
historical delivery manifests. The initial audit reconciled metadata and recorded a file-level destination plan.
The subsequent migration is documented in [Scene Asset Installation](SCENE-ASSET-INSTALLATION.md);
current mappings are in `resources/scene-bundles/`.

## Verified scope

| Resource | Old GitHub delivery count | Actual bundle file count |
| --- | ---: | ---: |
| Five-finger CPU | 874 | 866 |
| Five-finger render/control | 1,187 | 369 |
| Full40 render/control | 7,038 | 6,525 |

Counts exclude the two archive-level wrapper files. They include the bundle's
embedded manifest; external dependencies are counted separately. The canonical
`*-files.json` lists exclude their own embedded manifest record, avoiding a
self-reference, and exclude files acquired separately.

The three scene archives and the H01 reproduction archive were read completely;
archive sizes, archive SHA256, and each member SHA256 were verified. Scene
archives are pinned by immutable revision in `resources/scene-downloads.json`.
The current dataset repository was completely enumerated at revision
`01d2aaab944796ea9d8c2cb307de52e74f078a4d`: 11,467 files, including 5,400 Parquet
files, 5,400 MP4 files, 324 JSONL files, 340 JSON files, one dataset card and two
extensionless repository files. No standalone scripts or nested archives were
found in that tree. Dataset contents were not downloaded or independently hashed;
LFS hashes and Git blob IDs in the plan are remote metadata, not local validation.

The nested `bundle/resources/full40.tar.zst` has now also been decompressed and
all 1,680 member hashes verified (40 MJB models, 800 NPZ states, 840 JSON records).
Its archive paths begin with `full40/`; the canonical physics inventory is relative
to that root. After normalizing this prefix, all entries match. The earlier
network-related verification limitation was resolved during migration.

## Corrections

- Refresh the three delivery inventories, current file inventories, catalog
  counts and SHA256 bindings, and scene download pins.
- Retain `original_manifest_file` as historical provenance. Use
  `current_manifest_file` for current archive member identity.
- Current file manifests describe delivered files only. External SONIC weights
  and other explicit dependencies remain in `external_dependencies`.
- Full40's embedded delivery manifest and HF sidecar listed a nonexistent
  `bundle/README.txt` and omitted `bundle/files.json`. The canonical inventories
  now match the actual archive. The HF sidecar correction is recorded in
  `resources/hf-manifest-correction.json`. Historical manifests inside the archive
  are not rewritten by this metadata-only correction.
- Recompute the stale catalog hash of the existing publication-scope metadata;
  the publication-scope document itself is unchanged.

For a legacy extracted archive whose embedded listing is stale, use both explicit
canonical inventories:

```sh
python tools/prepare_scene_bundle.py verify \
  --delivery /absolute/path/to/full40-delivery \
  --delivery-manifest resources/full40-render-control-delivery.json \
  --file-manifest resources/full40-render-files.json
```

This still checks every delivered file, rejects extra or missing files, and checks
the embedded manifest's actual bytes. It uses the corrected external listing to
define membership instead of trusting historical embedded membership.

## Destination decisions

| Destination | File classes |
| --- | --- |
| HF | Dataset trajectories, videos, TacMaps, metadata, scene/robot geometry, textures, initial states, static tactile calibration, model weights and tokenizer resources |
| GitHub | TacMap generation, control, scoring, teleoperation, rendering, conversion and validation code; operational configuration; Docker/build/install recipes; tests |
| HF and GitHub | Licenses and provenance that must accompany assets and code; HF artifact inventories paired with pinned GitHub resource bindings |
| Upstream dependency registry | Compiled wheels, system packages, drivers and container images, if present; never silently reclassify them as project source |

Classification is file-level: a Python script inside a scene directory goes to
GitHub, while tactile calibration JSON inside a Python package remains an HF
asset. Third-party code keeps its upstream license and should be version-pinned
or explicitly vendored, rather than relabeled as original project code.

H01 is only partly separated: its archive still contains native controller C++
reference files, HTML templates, and runtime configurations. Tokenizer files,
recorded policy-reference data, layouts and scene resources remain on HF.

| Archive | HF | GitHub | Metadata/licenses in both |
| --- | ---: | ---: | ---: |
| Full40 render/control | 5,413 | 1,095 | 19 |
| Five-finger render/control | 294 | 46 | 31 |
| Five-finger CPU | 836 | 19 | 13 |
| H01 reproduction | 418 | 197 | 2 |

These counts include archive-level wrapper files. Nested members are listed
separately and must not be added to outer-archive counts as unique physical files.
The GitHub entries include configuration and documentation, not only source.
Content review during migration reclassified 58 JSON files containing geometry,
collision shapes and asset metadata as HF scene data; see
`resources/scene-classification-refinements.json`.
All 11,467 dataset repository files remain on HF. The migration uses these decisions to move code to GitHub, deduplicate identical
Git sources, and assemble the original runtime paths while preserving licenses
and asset identities.

See `resources/file-destinations.json` for each file's path, identity, destination
and reason, and `resources/manifest-reconciliation.json` for additions, removals,
changed hashes and remaining historical embedded-manifest differences.

## Reproduce

`tools/resources/audit_hf_archives.py` audits a pinned archive with optional
`--local` bytes. `audit_hf_tree.py` enumerates the complete paginated HF repository
tree at a fixed revision. `reconcile_hf_manifests.py` consumes those audit records
and the checked HF sidecars to regenerate inventories and the destination plan.
The audit scripts require `requests` and `huggingface_hub` for network access;
archive inspection and canonical inventory validation use the standard library.
`audit_nested_archive.py` can repeat the nested-member check using the
verified parent audit; it additionally requires the `zstd` executable.
