# Scoring Extension Provenance and Third-Party Notices

- **Five-Finger Stage Observers**: Locked by per-file SHA-256 in `source-lock.json` (`vendor/fivefinger/stage_only_provenance.json`, aggregation base `750269cbc570cba2ce63ea2b09422e4d2857da90`, observer base `903314a3d265e1e7a79ef896f8031508d02de207`).
- **Full40 Scoring & Native Snapshot Reader**: Reuses the frozen 40-task rubric, task-ID mapping, and native C++ trajectory reader (`native/`).
- **Bundled Python Wheels**: Retain their respective upstream licenses and `.dist-info` notices inside `runtime/wheels/`. No scene assets, demonstration datasets, or policy weights are bundled in this directory.

## Source restoration and native migration

The nine `vendor/fivefinger/` files were restored byte-for-byte from the owner's
historical `guobench-stage-scorer` task-runtime snapshot, matching every original
`source-lock.json` identity. Original `stage_only_provenance.json` is retained.
No new blanket license is applied by restoration. `restored-sources.json` records
only source/config identities; no datasets, weights, credentials or binaries were
copied. Existing upstream terms continue to apply.

Current Main runtime selection is separately pinned in `current-source-lock.json`.
Its original code/config files stay in their existing repository locations and are
materialized unchanged for imports. The native C++ source is unchanged; local
builds and receipts remain outside the scoring source package.

The historical full40 scorer/config files used by the gripper archive protocol
were restored from the original scorer snapshot on the resource server, matching
the existing source-lock identities. The original archive finalizer and its
scorer pins are preserved under `vendor/gripper/`; `gripper-protocol.json` records
the original plan binding. This restores a distinct historical protocol rather
than changing current Main scoring.

The new gripper runtime additionally binds the original physical observer and
dependencies in `vendor/gripper/physical/provenance.json`: 32 exact original
files, 514708 bytes; 27 existing matching repository sources are reused and five
missing files are restored. The observer is explicitly the historical `bbbd6e…`
version, not current Main's similarly named module. Python/config identities
match the original server `MANIFEST.json`; the small camera JSON independently
matches the frozen Full40 asset pin. Existing original notices/terms continue;
restoration adds no blanket third-party license. No scene binaries or models are
included. The missing 2888-byte four-task contact helper remains recorded as
missing; the R06-derived runtime shim is separately identified.
