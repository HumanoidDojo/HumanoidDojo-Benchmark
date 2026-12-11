# Native training behavior comparison

Prepare two isolated project directories with existing `envs/`, `data/` and
`configs/<MODEL>.json` bindings. The before and after configurations must select
the same original inputs, accepted package pins, GPU indices and seed. Model
weights and data stay in their existing locations. Do not put a run under an
original training output directory.

Run with the model's actual Conda Python (no Docker):

```bash
/path/to/conda/env/bin/python -I -B portable/conda_training/tests/compare_training.py \
  --model XR1 --before /checkouts/before --after /checkouts/after \
  --project-before /isolated/project_before \
  --project-after /isolated/project_after \
  --report /isolated/reports/XR1-comparison.json --execute
```

The harness records both exact commands, effective configurations and hashes,
real environment probes, source/worker hashes, native training reports and loss
records. It compares all named model tensors in the native final artifacts.
Safetensors comparisons use each tensor's shape, dtype and exact payload,
independently of path metadata or file-header serialization. Different payloads
receive a numerical comparison; Torch/Orbax checkpoints are loaded on CPU and
compared by parameter name. The report does not declare inference reload or
convergence validated. A missing emitted native loss record is reported as
missing rather than synthesized from parameter changes.

Omit `--execute` to compare already completed jobs. The default output directory
is `<project>/runs/<model.lower()>-two-update`; `--run-name` selects another new
name. `--execute` refuses to overwrite an existing output or log. CPU comparison
may run while another agent performs inference, provided its memory and I/O
requirements do not interfere with that work.

If an exact before/after comparison fails, measure the unchanged original's own
repeatability with `repeat_original_training.py --comparison <report.json>
--output <fresh-run> --log <fresh.log> --report <control.json> --execute`, using
the model's Conda interpreter. The control reuses the recorded original command,
actual GPU indices, configuration and seed with a fresh output. It runs the full
original preparation/cache path. Its result never waives the separate strict
before/after comparison. `check_groot_augmentation_seed.py` is a smaller CPU
diagnostic for the recorded native transform; it is not a training control.

`compare_fastwam_derived_inputs.py` compares generated T5 tensors and every
statistics field. It separately reports the active global min/max fields, so
inactive mean/std rounding differences cannot be mistaken for a demonstrated
cause of training parameter differences. It leaves preparation and caches intact.
