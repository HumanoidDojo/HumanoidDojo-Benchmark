# Repository entry points

| Entry | Role |
|---|---|
| `tools/setup_training.py` | Independent pinned Conda policy environments |
| `tools/train.py` | Existing native trainers; Main task and existing-data selection |
| `tools/prepare_smoke_data.py` | Explicit complete-episode selection for bounded software checks |
| `tools/setup_evaluation.py` | Native simulator and Isaac environment installation |
| `evaluate.py` | Native Main closed-loop evaluation and custom policy interface |
| `tools/tasks.py` | Explicit Main/Dex/Tac/Real metadata and dataset crosswalk |
| `tools/score.py` | Versioned offline native scoring |
| `tools/verify_refactor.py` | Paired CPU regression and frozen source identity checks |
| `tools/compare_behavior.py` | Explicit paired numerical/scoring execution evidence |
| `tools/evaluate_suite.py` | Independent Wuji and gripper suite contracts and saved native model adapters |

Original method, controller, recipe and scene paths remain intact for behavior preservation. See [migration status](docs/SIMPLIFICATION.md) and [acceptance matrix](resources/acceptance-matrix.json) before interpreting availability as validation.
