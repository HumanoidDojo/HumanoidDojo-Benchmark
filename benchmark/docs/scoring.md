# Stage-Completion Scoring Rules and Numbering Boundary

Stage scoring uses frozen specification **`phase-completion-v1-20261203`** (`sources/scoring/robocasa-tools/`, rubric `SHA-256: 9802333a14af17efffa3f15d6fa0a5869c708e1e98160381f5a15dfa13bf090a`) with canonical public task IDs (`user-reordered-20261128-v2`) translated at the boundary by `tools/task_registry.py`:

- **Stage Points**: A completed stage receives its full weighted stage budget (`100 * d_i * k_i / sum(d * k)`); confirmed incomplete stages receive `0`; unmeasured/invalid runs record `null` (never silently zero-filled).
- **Episode Success (`SR`)**: Requires valid execution, episode termination within budget, completion of all stages, satisfied terminal/safety constraints, and zero disqualifying faults.
- **Progress Score (`PS`)**: Valid unsuccessful episodes retain earned stage progress points; quality telemetry and recoverable re-grasps are diagnostic only and apply zero score penalty.

Run `./isolated.sh score <output_dir>` over `observations.jsonl` to produce `scores.jsonl` (see [`numbering.md`](numbering.md) for schema examples).
