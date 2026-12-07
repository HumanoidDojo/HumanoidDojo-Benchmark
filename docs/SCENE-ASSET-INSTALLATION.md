# Install scene assets with Git-managed runtime code

Scene release v1.1 separates resource files on Hugging Face from executable code
and operational configuration in this repository. Dataset trajectories, videos,
TacMaps, robot geometry, scene models, textures and initial states stay on HF.
The dataset repository itself is unchanged by this migration.

## Locations

- `runtime/scene-bundles/`: code, runtime configuration, and retained attribution.
- `resources/scene-bundles/<bundle>.json`: exact mapping from Git source files and
  HF assets to their original runtime paths, including sizes and SHA256 hashes.
- `resources/scene-downloads.json`: immutable HF asset archive downloads.
- HF `scenes/v1.1/`: asset-only archives and asset manifests.
- `resources/legacy/`: fixed historical references for previous mixed bundles.

For example, five-finger TacMap generation is now maintained at
`runtime/scene-bundles/fivefinger-cpu/python/contact_depth.py`. Static tactile
sampling layouts and robot geometry stay in the HF assets. Files with identical
content share one Git source; the inventory materializes all required runtime
paths when installing. The migration preserves algorithm bytes and parameters.

## Assemble a runtime

Use the scene downloader to obtain a pinned archive. For private HF access, pass
an explicit token file to the downloader; do not add credentials to Git.

```sh
python tools/scenes.py download --bundle fivefinger-cpu \
  --output /absolute/downloads/scenes --token-file /absolute/private/hf-token
python tools/assemble_scene_bundle.py --bundle fivefinger-cpu \
  --archive /absolute/downloads/scenes/fivefinger-cpu-assets.tar.gz \
  --output /absolute/workspaces/fivefinger-cpu
python tools/prepare_scene_bundle.py verify \
  --delivery /absolute/workspaces/fivefinger-cpu
```

The output must be a new directory outside the checkout. The assembler checks:

1. The complete HF archive size and SHA256.
2. Every asset's path, size and SHA256, and the complete asset membership.
3. Every Git code/configuration file against the current Git inventory.
4. Duplicate names, unsafe paths, symlinks and conflicting code/asset overlaps.

Only after validation does it expose the assembled directory. Assembly preserves
original runtime paths and regenerates the mixed runtime inventory for that
installation; the downloadable HF archive remains asset-only.

The three regular bundles retain `bundle/` beneath the output directory. Existing
launchers therefore run from `/absolute/workspaces/<bundle>/bundle`. To assemble
an environment with external controller weights, use the existing
`tools/prepare_scene_bundle.py prepare` flow on the verified assembled delivery.
Controllers, third-party runtimes, container images and policy checkpoints are
still explicit external dependencies.

```sh
python tools/scenes.py download --bundle fivefinger-render-control \
  --output /absolute/downloads/render --token-file /absolute/private/hf-token
python tools/assemble_scene_bundle.py --bundle fivefinger-render-control \
  --archive /absolute/downloads/render/fivefinger-render-control-assets.tar.gz \
  --output /absolute/workspaces/fivefinger-render-control
```

Use the same commands with `full40-render-control` for the 40-task scene bundle.
The nested Full40 physics archive remains an HF resource.

## Update algorithms without republishing assets

After editing existing Git-managed runtime code, update its Git inventory:

```sh
python tools/resources/refresh_scene_code.py --write
```

Commit the source and updated inventories together. The HF asset archive and its
SHA256 remain unchanged. The code hash embedded in an HF asset header is original
release provenance, not a requirement that forces future code changes into HF.
The assembler validates current code against Git and assets against their pinned
HF inventory independently. Changes to actual geometry or other resource content
still require a new HF resource version.

## H01 reproduction

The dedicated `portable/xr1_h01/fetch.py` and `install.py` flows consume the new
asset archive and assemble Git code automatically. The runtime template,
configuration overrides, external SONIC controllers and formal policy checkpoint
requirements are unchanged. Follow the H01 reproduction guide for the complete
workflow; simply extracting the asset archive is not an executable installation.

## Historical releases and validation

Legacy HF revisions remain immutable and can still be downloaded using the pins
in `resources/legacy/`. Old mixed bundles are removed from the current HF tree
only after their asset-only replacements and Git source commit are published.
This does not rewrite HF history or alter training data.

See `resources/scene-migration-validation.json` for validation scope. CPU physics
and tactile checks do not claim GPU rendering or policy rollout acceptance.
Third-party code and assets retain their original license notices.
