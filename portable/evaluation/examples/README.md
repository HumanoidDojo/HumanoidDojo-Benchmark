# Custom model adapter template

From the repository root, run `python3 -I -B evaluate.py init-adapter --name MyModel --output /absolute/new/adapter`. This creates `model.json` and `new_model.py` together. Implement the loader/predictor and select your Conda Python with `--policy-python /absolute/env/bin/python` before evaluating. The template is intentionally not a trained policy.

For an existing architecture, add `--from-model XR1` (or another preset). This creates an configuration for the existing inference implementation for that loader; compatible trained weights and the documented runtime are still required. Your display name is unrestricted.

See the [unified evaluation interface](../README.md#3-connect-your-own-model) for observations, physical actions, resources, and lifecycle methods.
