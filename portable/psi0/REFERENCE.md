> rc4 归档资料：下文保留父候选的操作与验收描述，不表示本方法目录具备相同运行能力。请先阅读[当前范围](../../docs/CURRENT-SCOPE.md)；以根 README 的入口说明为准。

# Historical Apartment reference checkpoint

This entry admits the completed 40,000-update Apartment Psi0 checkpoint with SHA-256 `5cc8a920ec207e45c143aa4c69066d3891e02e2985d5f2cab48061d493a5f932`. It was trained on the historical Dataset.v3 H01–H10 view: 477 episodes, 427,031 frames at 30 Hz. H01 contributes 50 episodes. It is not a model trained using the current Dataset.v4 all-50-per-task recipe.

Its hand targets come from reordered `action.wbc` values. Its original `dataset_statistics.json` must accompany the checkpoint. Do not substitute the H01 diagnostic statistics or Dataset.v4 teleoperation targets. The 43 joint names and 78 output names match the H01 simulation interface; the data provenance remains distinct.

`prepare_reference.py` binds the audited original checkpoint and metadata in a new directory. It preserves all original files and adds `reference-binding.json`, including checksums, source/foundation identity, historical action semantics, and training step. The current admission is specific to this audited checkpoint; other checkpoints require their own provenance audit. The private audit receipt contains internal paths and is not a public download manifest.

```sh
/usr/bin/python3 -I -B portable/psi0/prepare_reference.py \
  --checkpoint /absolute/reference/checkpoint --audit /absolute/private-audit.json

/usr/bin/python3 -I -B portable/psi0/run_inference.py \
  --checkpoint /absolute/reference/checkpoint --data /absolute/h01-observation-view \
  --weights /absolute/foundation --clip /absolute/clip \
  --image sha256:IMMUTABLE_IMAGE_DIGEST --gpu 0 \
  --output /absolute/reference/runs/inference-v1

/usr/bin/python3 -I -B portable/psi0/closed_loop/run.py \
  --workspace /absolute/reference --run-name closed-loop-v1
```

The inference check uses three real V4 H01 observations to validate the interface. It does not claim those observations are the historical training view and does not calculate model accuracy against V4 action targets. It reads normalization only from the historical checkpoint. The loader restores the single omitted tied `lm_head` alias exactly as the archived implementation does, then strictly checks the entire model state. It does not relabel the checkpoint as step 50 or alter the weight file.

Default GPU admission rejects existing compute processes. If desktop sharing is active, an explicit `--allow-desktop-process /opt/todesk/bin/ToDesk_Session` permits only that executable, verifies its identity, limits its reported memory to 1 GiB, and records the admission. No existing process is stopped. This option is available on inference and closed-loop entries.

Run receipts must distinguish interface validation, execution validity, task success and stage score. Initial-state independence remains unproven; `formal_denominator` stays zero. A completed historical-weight reference run is not a current V4 benchmark result or a release approval. Final publication remains manual.

Validation completed on 2026-12-06: three real-observation predictions passed; H01 recorded 900 policy calls and 91,000 physics steps. The actual outcome was timeout/failure, 0/100, with valid execution. Independent CPU replay matched the entire score projection. A second replay confirmed the corrected checkpoint-bound episode ID leaves phase decisions and evidence unchanged. See validation/m3/historical_h01_40000.json.
