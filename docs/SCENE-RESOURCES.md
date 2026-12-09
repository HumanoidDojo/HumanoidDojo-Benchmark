# Scene Bundles and External Controller Dependencies

For the current `scenes/v1.0/` asset-only Hugging Face archives and Git-managed runtime assembly workflow, follow **[`SCENE-ASSET-INSTALLATION.md`](SCENE-ASSET-INSTALLATION.md)** first. This document describes how external controller weights and OptiX runtime files are fetched and bound when assembling full simulation runtimes.

| Scene Bundle | Included Archive Entries | External Controller / Driver Files |
| :--- | ---: | ---: |
| `full40-render-control` | 7,038 | 8 |
| `fivefinger-render-control` | 1,187 | 2 |
| `fivefinger-cpu` | 874 | 2 |

## Fetching Explicit External Controller Dependencies

External controller weights and OptiX data are fetched directly from pinned official HTTPS URLs listed in [`resources/controller-acquisition.json`](../resources/controller-acquisition.json) and verified by byte size and SHA-256:

```bash
/usr/bin/python3 -I -B tools/prepare_scene_bundle.py verify   --delivery /srv/dojo-downloads/full40-delivery

/usr/bin/python3 -I -B tools/fetch_scene_dependencies.py   --bundle full40-render-control   --output /srv/dojo-private/full40-dependencies

/usr/bin/python3 -I -B tools/prepare_scene_bundle.py prepare   --delivery /srv/dojo-downloads/full40-delivery   --dependencies /srv/dojo-private/full40-dependencies   --output /srv/dojo-private/full40-runtime
```

Swap `--bundle` to `fivefinger-render-control` or `fivefinger-cpu` for five-finger suites. Assembled runtime directories contain user-fetched third-party weights and are for local read-only execution only (do not re-upload assembled runtime directories as public weight-free archives).

## Upstream Controller Sources

- **GEAR-SONIC**: [NVIDIA/GEAR-SONIC](https://huggingface.co/nvidia/GEAR-SONIC) (encoder/decoder ONNX checksums matched to frozen scene configs).
- **GR00T WBC**: [NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl).
- **SIMPLE**: [physical-superintelligence-lab/SIMPLE](https://github.com/physical-superintelligence-lab/SIMPLE).
- **NVIDIA OptiX Data**: Extracted via `dpkg-deb` from the pinned official NVIDIA `.deb` package without modifying host drivers.
