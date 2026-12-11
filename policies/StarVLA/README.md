> Current status: method archive only. A runnable, accepted Conda training/evaluation adapter has not been implemented for this method.

# StarVLA Method Archive

This directory archives the source inventory, recipe metadata, and observed dependency versions for `StarVLA` ([`github.com/starVLA/starVLA`](https://github.com/starVLA/starVLA) / [`huggingface.co/StarVLA`](https://huggingface.co/StarVLA)). Model weights are not redistributed.

- **Pinned Source Inventory**: [`source-files.json`](source-files.json) (`228` files indexed).
- **Training Recipes**: [`recipe-index.json`](recipe-index.json) (`50 Hz`, `43`-D state / `78`-D action, horizon `16`, global batch `128`, LR `1e-5`).
- **Observed Dependency Snapshot**: [`environment-record.json`](environment-record.json).

`StarVLA` is retained as a reference method archive (`skipped_by_owner` in [`resources/model-status.json`](../../resources/model-status.json)). Note that two upstream Franka example placeholder scripts contain indentation errors and are unrelated to the HumanoidDojo training entrypoint.
