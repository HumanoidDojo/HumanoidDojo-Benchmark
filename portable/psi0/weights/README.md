# Psi0 Foundation & CLIP Weight Acquisition and Checksum Verification

This directory provides stdlib-only download and full-file SHA-256 verification utilities for the upstream weights required to fine-tune `Psi0` (no weight binaries are stored in Git):

| Component | Official Upstream Repository | Pinned Commit | Files |
| :--- | :--- | :--- | ---: |
| Psi0 Foundation & Action Header | [`USC-PSI-Lab/psi-model`](https://huggingface.co/USC-PSI-Lab/psi-model/tree/74d7abaa61b51dfe4e95f539a83738c276ce27b2/psi0/postpre.sonic1.0.unifolm.2609092156.40k) | `74d7abaa61b51dfe4e95f539a83738c276ce27b2` | 13 |
| CLIP Text Encoder | [`openai/clip-vit-large-patch14`](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41) | `32bd64288804d66eefd0ccbe215aa642df71cc41` | 7 |

Total payload: **20 files (`12,950,613,555` bytes, ~12.95 GB)** indexed in [`manifest.json`](manifest.json). Weights are not needed if you are only using HumanoidDojo tasks, scenes, or scoring tools.

## Download or Verify Existing Local Weights

```bash
# Download into a fresh directory outside the repository (~13.22 GB free space):
/usr/bin/python3 -I -B portable/psi0/weights/manage.py download   --output /srv/dojo-downloads/psi0-weights

# Or verify pre-downloaded directories offline without modifying them:
/usr/bin/python3 -I -B portable/psi0/weights/manage.py verify   --foundation /srv/dojo-downloads/psi0-weights/foundation   --clip /srv/dojo-downloads/psi0-weights/clip   --receipt /srv/dojo-checks/psi0-weights-verified.json
```

All upstream weights remain governed by their respective upstream terms; the repository MIT License does not apply to external model checkpoints.
