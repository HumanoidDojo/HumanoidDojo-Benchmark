# Third-Party Sources and Distribution Scope

Resources were collected from an existing five-finger deployment snapshot. Source evidence and byte hashes are recorded in `manifests/source-lock.json`. Packaging does not change the licenses of original source code or assets.

- Native Wuji tactile layout, pixel mapping, and URDF: `python/g1_wuji/tactile_assets/SOURCE.json` identifies the DexTaG repository and pinned commit `b4f5fd0f443969c02c1d6cde86de09c487d163b2`. The original `LICENSE_DexTaG` is retained. This attribution does not automatically cover other scene assets.
- Simulation tactile adaptation and ContactDepth: copied from the deployed five-finger runtime; hashes are recorded in the manifests. A minimal module entry supports independent imports.
- MuJoCo, NumPy, SciPy, and other Python dependencies: offline wheels were removed from the public archive. `runtime/requirements.lock`, `runtime/requirements.lock.txt`, and `manifests/wheels.json` preserve version and provenance information. Obtain dependencies from their official distributions with their license materials.
- Meshes, textures, robot assets, and external SONIC weights: deployment snapshots and hashes are recorded. Packaging and technical verification do not establish redistribution rights for every component. SONIC weights are external and are not distributed in this archive.

Maintain component-specific provenance and license records. CPU verification does not replace rendering, control, training, scoring, or license review. Consult the repository-level third-party notices for the release context.
