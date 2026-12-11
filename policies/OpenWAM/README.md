> Current status: method archive only. A runnable, accepted Conda training/evaluation adapter has not been implemented for this method.

# OpenWAM Method Archive

This directory archives the source inventory, dependency observation record, and configuration references for `OpenWAM` ([`OpenWAM/OpenWAM-Alpha-Pretrain-Foundation-Model`](https://huggingface.co/OpenWAM/OpenWAM-Alpha-Pretrain-Foundation-Model)). Model weights are not redistributed.

- **Pinned Source Inventory**: [`source-files.json`](source-files.json) (`1,723` files indexed).
- **Recipe Index**: [`recipe-index.json`](recipe-index.json).
- **Observed Dependency Snapshot**: [`environment-record.json`](environment-record.json).

`OpenWAM` is retained as a reference method archive (`skipped_by_owner` records its historical status in [`resources/model-status.json`](../../resources/model-status.json)). An independent Conda training adapter and explicit resource bindings still need to be implemented and validated.
