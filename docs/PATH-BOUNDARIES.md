# Provenance Path Sanitization and Runtime Boundaries

Archived provenance manifests under `benchmark/` sanitize historical internal server strings into `private-provenance:sha256:...` tokens while preserving relative file paths, SHA-256 digests, and source version identifiers (see `release/provenance-export.json`).

- **Explicit Inputs Only**: Public CLI commands (`humanoiddojo`) and `portable/` launchers require explicit absolute paths for datasets, scene bundles, container images, weights, and fresh output directories. They never fall back to `$HOME`, Conda environments, or implicit Hugging Face caches.
- **Host Path Guards**: Path checks inside `portable/` and isolation scripts exist solely to reject accidental host-directory overlap or in-repo writes.
