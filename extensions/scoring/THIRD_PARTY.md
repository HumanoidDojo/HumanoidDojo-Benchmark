# Scoring Extension Provenance and Third-Party Notices

- **Five-Finger Stage Observers**: Locked by per-file SHA-256 in `source-lock.json` (`vendor/fivefinger/stage_only_provenance.json`, aggregation base `750269cbc570cba2ce63ea2b09422e4d2857da90`, observer base `903314a3d265e1e7a79ef896f8031508d02de207`).
- **Full40 Scoring & Native Snapshot Reader**: Reuses the frozen 40-task rubric, task-ID mapping, and native C++ trajectory reader (`native/`).
- **Bundled Python Wheels**: Retain their respective upstream licenses and `.dist-info` notices inside `runtime/wheels/`. No scene assets, demonstration datasets, or policy weights are bundled in this directory.
