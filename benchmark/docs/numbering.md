# Canonical Task Numbering Migration Protocol

Public benchmark interfaces use canonical numbering **`user-reordered-20261128-v2`** (`public/tasks.json`), mapped at the API boundary from the frozen internal runtime namespace **`runtime-full40-20261203-snapshot`** via `manifests/task-numbering.json`.

25 of the 40 `Main` tasks were reordered for canonical presentation (for example, public `R01` barcode scanning maps to internal runtime `R08`, and public `H04` washing-machine opening maps to internal runtime `H07`). Scene geometry, 800 frozen initial states, master/episode seeds, object/joint names, and scoring thresholds remain unchanged.

## 1. Dataset Metadata Translation (`./isolated.sh data <output_dir>`)

Reads `dataset.input.jsonl` and writes `dataset.public.jsonl`, translating `task_id` to canonical public numbering while preserving `runtime_task_id`, `episode_id`, `split` (`train` / `val` / `test` / `unassigned`), `task_index`, `files`, and `prompt` without rewriting Parquet or MP4 payloads:

```json
{"numbering_version":"runtime-full40-20261203-snapshot","task_id":"R08","episode_id":"ep-0001","split":"train","task_index":17,"files":[{"path":"R08/episode.parquet","sha256":"..."}]}
```

## 2. Scene & Initial-State Resolution (`./isolated.sh scene <output_dir>`)

Reads `scene-request.json` and writes `scenes-resolved.json` (and optionally stream-extracts `.mjb` and `initial-XX.npz` into `scene-assets/<public_id>/` when `"materialize": true`):

```json
{"numbering_version":"user-reordered-20261128-v2","task_ids":["R01","H04"],"trial_indices":[0,19],"materialize":false}
```

## 3. Stage Scoring Boundary (`./isolated.sh score <output_dir>`)

Reads `observations.jsonl` (requiring an explicit `numbering_version` on every record), translates phase keys to internal runtime IDs for `TaskScorer`, and emits `scores.jsonl` with canonical public IDs in `snapshot` and raw runtime evidence in `runtime_evidence`.
