# Original XR1 / Psi0 Wuji inference sources

This package separately preserves the CODE snapshots used for original Wu inference without changing shared Main or the original 29-file training overlay.
All 105 XR1 Python sources match deployment_manifest SHA values; two original
Apache licenses are also preserved. All 107 Psi0 Python sources match code_checksums, with the repository's
Psi0 Apache license. See `provenance.json` for per-file origins, sizes, and SHA values, and
`evidence/` for original inventories. Weights, processors, environments, and data are not included.

Original Psi0 Wu inference model sources differ from shared Main, particularly strict loading and nonpersistent FP32
rotary buffers. Preserve that implementation; identical model names or action dimensions do not make versions interchangeable.

Create the private resource topology required by the original profile with an explicit processor:

```bash
python portable/conda_training/specialized/postdit/inference_source/prepare.py \
  --model XR1 --processor /absolute/models/xr1-original-processor \
  --output /absolute/resources/new-xr1-wuji
```

The new directory's `code` points to the hash-verified sources in this package and `processor` to the supplied resource.
The runtime's original `XR1-wuji` / `Psi0-wuji` profile receives `model_dir` separately. This step
checks paths without importing models or using a GPU. Actual reload and action predictions require separate acceptance.

The original XR1 profile's historical provenance lists four tasks, but its frozen tasks file contains only ODEN.
An explicit task configuration binding adds S02/S03/COFFEE from the original complete r02 four-task file while preserving
the current profile's ODEN prompt, initialization, and other fields. r02's ODEN differs from the later configuration, so do not
replace the entire file. See `evidence/xr1-original-fourtask-tasks*` for the original full configuration and origin pin,
and `evidence/xr1-task-admission-correction.json` for the correction. Frozen policy/tasks and historical provenance
retain their bytes. Completing configuration does not mean those three tasks were fully present in this profile previously.

Existing original 40k resources have different tactile variants: XR1's original profile supports no-touch and the 835-tensor post-DiT
tactile model. Psi0's original profile uses 961-tensor no-touch and 971-tensor layerwise-concat touch models.
The later 979-tensor Psi0 post-DiT model adds eight fusion parameters and requires a separate explicit profile that installs
the original fusion module during model construction and strictly loads everything. The old concat loader must not ignore those keys.
`prepare.py --model Psi0 --variant postdit ...` copies the 106 unchanged original sources into a new private CODE directory,
and binds the sole different model core and fusion module to the versions in the original 29-file training inventory.
Both original extension files and their separate pins are in `postdit_extension/`; the old 107 sources remain unchanged.
This branch must not load fusion parameters while still executing the old concat forward. Its original loader also reads the complete
foundation directory; the processor argument must point to a directory containing original configuration, tokenizer, and base weights.
See the actual resource inventory in `validation/simplification/XR1-Psi0-Wuji-existing-artifacts-summary.json`.

Original 40k weights were actually reloaded in independent Conda environments and produced full 104-dimensional physical actions for all four tasks:
XR1 noTac 815 BF16, XR1 post-DiT Tac 835 F32, Psi0 noTac 961, and new post-DiT Tac 979 all passed.
The old Psi0 concat 971 model also passed loading, finite actions, and presence masks. Touch affected the first three tasks,
but COFFEE's weak-contact actual and zero inputs produced identical tokens and actions through the original encoder.
Value sensitivity for that observation remains false; the original model was not changed to manufacture a difference. See
`XR1-Psi0-Wuji-existing40000-neural-summary.json`. These zero-update offline software checks of existing models
are not fresh 40k training or closed-loop scoring in this round.

The new 979 recipe uses a separate `psi_postdit_policy.py`:

```python
policy = load_policy(resources, model_dir, task="S01", device="cuda:0")
action = policy.infer(rgb, state72, tactile, enabled=True)
```

`prepare_model_view(run_dir, clip, output)` first binds original checkpoint-local configuration, statistics, tactile
contracts, and explicit CLIP caches. `load_policy` verifies the original core, all 979 tensors, and four English caches,
preserving original FP32 rotary buffers and mixed parameter dtypes. `infer` forwards the original normal/RTC implementation;
previous, inference_delay, and previous_shift remain unchanged; presence supports explicit per-hand switches. Public API
action SHA values for all five COFFEE modes match direct original calls; see `Psi0-Tac-Wuji-postdit-public-api-equivalence.json`.
No additional RTC guidance neural check was executed; parameter forwarding has CPU interface tests.

Original Python bytes, licenses, and copyright headers are preserved. As with other original models in this repository,
external processors, weights, and data remain subject to their own licenses and download terms.
