# Psi0 Sample Download and Isolated Conversion Verification

Summary of the end-to-end CPU verification for downloading a pinned Dataset (v1.0) sample from Hugging Face (`HumanoidLab/HumanoidDojo`), verifying SHA-256 checksums, and converting it offline into the `Psi0` training view:

| Item | Verified Result |
| :--- | :--- |
| Upstream Dataset | `HumanoidLab/HumanoidDojo` (Dataset v1.0) |
| Sample Bundle | `h01-episode0` (`Main / Apartment / H01 / 30 Hz / episode 0`) |
| Payload Integrity | 6 files (`2,192,793` bytes), all file sizes and SHA-256 digests matched |
| Converted View | 1 episode, 702 frames, 43-D state, 78-D action, byte-identical video copy |
| Source Protection | Post-conversion re-verification confirms all 6 source files remain unmodified |
| Container Isolation | Digest-pinned Python container, `--network=none`, read-only repo/input mounts, `/tmp/packages` wheel install, CPU only |

For step-by-step reproduction commands, see [`PSI0-QUICKSTART.md`](PSI0-QUICKSTART.md) and [`portable/psi0/M3.md`](../portable/psi0/M3.md).
