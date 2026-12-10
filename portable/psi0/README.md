# Psi0 resources and legacy runtime helpers

Training now uses [the Conda training interface](../../docs/CONDA-TRAINING.md):

```bash
python tools/setup_training.py Psi0
python tools/train.py Psi0 --steps 2
```

The former Docker training launch/build interface has been removed. Source preparation, data conversion, weight acquisition, historical dependency records and legacy inference helpers remain here where needed. Current training uses `portable/conda_training/`; historical long-training recipes are not new acceptance claims.
