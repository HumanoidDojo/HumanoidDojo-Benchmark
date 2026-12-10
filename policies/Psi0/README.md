# Psi0 training

Use the independently configured Conda environment. Docker training is no longer exposed.

```bash
python tools/setup_training.py Psi0
python tools/train.py Psi0 --steps 2
```

Run from the repository root after installing prerequisites and providing data/weights. See [Conda training](../../docs/CONDA-TRAINING.md) for installation, GPU selection, resource paths and configuration. The default GPU count matches the accepted smoke recipe.

- [Configuration](../../configs/conda-h10/Psi0.json)
- [Pinned environment](../../environments/conda/Psi0/requirements.txt)
- [Two-update acceptance record](../../validation/conda-training/smoke-20261210.json)

Source inventories and historical recipes in this directory remain reference material. Two-update acceptance does not establish full-training convergence or evaluation success.
