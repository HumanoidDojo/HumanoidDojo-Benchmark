> Current native entry points: `python tools/setup_training.py GR00T`, `python tools/train.py GR00T`, and `python evaluate.py export --model GR00T --checkpoint TRAINING_RUN --output NEW_EXPORT`. Evaluate the exported `model.json` and checkpoint together to retain the saved FPS/horizon. See [Conda evaluation](../../portable/evaluation/README.md) and [migration evidence and remaining acceptance](../../docs/SIMPLIFICATION.md). The records below retain their original validation scope.

# GR00T training

Use the independently configured Conda environment. Docker training is no longer exposed.

```bash
python tools/setup_training.py GR00T
python tools/train.py GR00T --steps 2
```

Run from the repository root after installing prerequisites and providing data/weights. See [Conda training](../../docs/CONDA-TRAINING.md) for installation, GPU selection, resource paths and configuration. The default GPU count matches the accepted smoke recipe.

- [Configuration](../../configs/conda-h10/GR00T.json)
- [Pinned environment](../../environments/conda/GR00T/requirements.txt)
- [Two-update acceptance record](../../validation/conda-training/smoke-20261210.json)

Source inventories and historical recipes in this directory remain reference material. Two-update acceptance does not establish full-training convergence or evaluation success.
