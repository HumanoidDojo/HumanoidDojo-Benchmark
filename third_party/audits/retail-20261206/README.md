# Retail & Convenience-Store SimReady Props and Surface Texture Audit

Provenance and license verification for the 18 NVIDIA SimReady asset classes (381 scene instances) and baked surface textures used in the five-finger Convenience Store and Retail environments:

- **18 NVIDIA SimReady Asset Classes (`CC-BY-4.0`)**: Verified against `nvidia/simready-assets` at pinned revision `99bb6c7c1247ff3a1f63e484996336e9e35b9cf8`. Per-asset license files are preserved verbatim in `third_party/simready-notices/`, and 83 delivered files match upstream LFS content SHA-256 digests (`resources/simready-asset-attributions.json`, `resources/simready-file-bindings.json`).
- **Baked Surface Textures**: `resources/baked-texture-history.json` and `resources/current-recorded-baked-textures.json` document the 12 baked surface maps (3 limestone floor maps, 3 walnut countertop maps, 3 walnut back-panel maps, and 3 charcoal maps) and the 9 `pbr_uv_fix.usda` overrides.
- **Upstream Surface References**:
  - [Poly Haven `natural_walnut_veneer`](https://polyhaven.com/a/natural_walnut_veneer) (Jenelle van Heerden, [CC0 1.0](https://polyhaven.com/license))
  - [ShareTextures `limestone_1`](https://www.sharetextures.com/textures/floor/limestone_1) (historical 2022 CC0 1.0 archival evidence documented in [`docs/asset-license-review/CHAIR-FLOOR-UPDATE.md`](../../../docs/asset-license-review/CHAIR-FLOOR-UPDATE.md))
