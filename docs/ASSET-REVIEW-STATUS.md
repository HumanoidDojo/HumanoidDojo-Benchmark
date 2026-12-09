# Asset Provenance and Attribution Summary

This document indexes the component-level provenance audits stored under `third_party/audits/` and `docs/asset-license-review/`:

| Scope | Audit Directory / Reference | Coverage Summary |
| :--- | :--- | :--- |
| Robot & Hand Assets | [`third_party/audits/robot-20261206/README.md`](../third_party/audits/robot-20261206/README.md) | 6 pinned upstream repositories and licenses; 99 delivered robot files verified (97 exact upstream matches + 2 documented Wuji XML color diffs). |
| Retail & SimReady Props | [`third_party/audits/retail-20261206/README.md`](../third_party/audits/retail-20261206/README.md) | 18 NVIDIA SimReady asset classes with preserved per-asset license files and texture provenance records. |
| Office Chair & Floor | [`CHAIR-FLOOR-UPDATE.md`](asset-license-review/CHAIR-FLOOR-UPDATE.md), [`OFFICE-CHAIR-ACQUISITION.md`](asset-license-review/OFFICE-CHAIR-ACQUISITION.md) | Historical CC0 evidence for ShareTextures `Limestone 1` and official CAD provenance / external-dependency policy for the Wilkhahn AT chair (`third_party/audits/chair-20261206/`). |
| Cross-Bundle Inventory | `third_party/audits/general-20261206/` | File-level SHA-256 crosswalk (`asset-crosswalk.json`), 14 source groups (`source-groups.json`), and 34 preserved scene license notices (`notices/`). |

Upstream license notices are preserved verbatim without re-licensing third-party assets under the repository MIT License. Technical manifest consistency can be checked via `/usr/bin/python3 -I -B tools/check_release.py --technical-only`.
