# Repository Modules Overview

| Directory | Role |
| :--- | :--- |
| `.github/` | GitHub Actions CPU contract workflow and issue templates |
| `benchmark/` | Task definitions (40 Main tasks / 129 stages), numbering maps, manifests, and method archives |
| `datasets/` | Dataset (v1.0) file manifests and SHA-256 checksums |
| `dist/` | Prebuilt zero-dependency `humanoiddojo` Python wheel |
| `docs/` | Installation, runtime acceptance, scene assembly, and asset attribution documentation |
| `extensions/` | Scoring and task evaluation extensions |
| `policies/` | Isolated policy wrappers, Dockerfiles, and per-model configuration recipes |
| `portable/` | Turnkey reproduction and conversion pipelines (`xr1_h01`, `psi0`, `xr1`, `native`) |
| `release/` | Sealed file inventory (`FILES.json`) and candidate metadata |
| `resources/` | Model status, scene bundle manifests, and external controller acquisition records |
| `runtime/` | Git-managed scene runtime code and configuration paired with HF `scenes/v1.0/` archives |
| `src/` | `humanoiddojo` CLI package source |
| `tests/` | CPU contract, manifest audit, scene split, and scoring regression tests |
| `third_party/` | Preserved upstream license notices and asset provenance records |
| `tools/` | Candidate integrity verification, dataset download, and scene assembly utilities |

Demonstration payloads, pretrained/fine-tuned model weights, large scene archives, virtual environments, and credentials are hosted externally and excluded from this Git repository.
