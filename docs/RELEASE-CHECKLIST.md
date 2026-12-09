# Release Verification Checklist

Run `/usr/bin/python3 -I -B tools/check_release.py` to check manifest bindings and publication readiness gates:

- **Exit code `0`**: All recorded resource checksums and publication gates pass (`--technical-only` checks manifest SHA-256 consistency while still listing any open publication gates).
- **Exit code `1`**: Technical manifest or SHA-256 binding mismatch.
- **Exit code `2`**: Technical bindings are consistent, while one or more external publication gates (such as flipping private Hugging Face / GitHub repositories to public anonymous access) remain listed in `open_gates`.

## Pre-Public Checklist

1. Verify sealed candidate integrity with `/usr/bin/python3 -I -B tools/check_candidate.py`.
2. Confirm GitHub Actions workflow **`Methods CPU contracts`** passes on `main`.
3. Confirm `HumanoidLab/HumanoidDojo` (Dataset v1.0) and `HumanoidLab/HumanoidDojo-Scenes` (`scenes/v1.0/`) are accessible at their pinned revisions.
4. Confirm zero third-party foundation, fine-tuned, or controller weights are committed to Git.
