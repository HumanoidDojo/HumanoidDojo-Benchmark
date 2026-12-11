# Native scoring with the original rules

`tools/score.py` runs the scoring worker with an explicitly selected Python. No
Docker daemon, container image, model weights or implicit downloads are required.
Keep the scoring environment separate from model environments where their pins
conflict. Main observer-event replay uses the Python standard library only.

## Source and protocol selection

- `main` / `full40`: the **current scene installer's** unchanged Main stage
  scorer, rubric, thresholds and recovery policy. `current-source-lock.json`
  independently pins all 11 required source/config/numbering files. They are
  checked against the installer manifest and materialized byte-for-byte in a
  temporary import namespace. This protocol remains separate from the evaluation
  launcher's terminal-only `OutcomeMonitor`; its success definition is not changed.
- `fivefinger` / `dex`: original S01–S04 stage observers and `100*d*k/sum(d*k)`
  budgets, restored from the exact identities already declared by the historical
  `source-lock.json`. `restored-sources.json` records the restoration, and
  `vendor/fivefinger/stage_only_provenance.json` retains original provenance.
- `tac --variant fivefinger`: the same frozen S01–S04 physical scoring protocol
  for the four Wuji tactile configurations. This covers **4 of 8** Tac tasks and
  does not validate tactile model input or policy behavior.
- `tac --variant gripper`: the independently restored original gripper archive
  stage protocol (`gripper-archive-phase-completion-v1-20261203`), with its original
  `9802333a...` rubric and archive finalizer. It covers the four original runtime
  tasks I01/H04/O02/R05 and preserves their public-ID translation. It does not use
  today's Main rubric or rewrite the original terminal-only outcome.
- `real`: scoring is outside the current user-selected Real acceptance scope,
  which covers software startup, offline checks, data collection and training.
  This CLI rejects Real scoring and does not create a new success criterion.

`--check` checks **source identities only**. It does not claim that all runtime
libraries, complete policy rollouts or real hardware have been validated:

```bash
python tools/score.py --suite main --check
python tools/score.py --suite dex --check
python tools/score.py --suite tac --variant fivefinger --check
python tools/score.py --suite tac --variant gripper --check
```

The historical `source-lock.json` names a different Main snapshot from the current
installer. Its original scorer/config files are used only for the restored gripper
archive protocol. `gripper-protocol.json` and the original `vendor/gripper/scorer-pins.json`
bind those hashes to the historical gripper plan and archive replay source. The
two rubrics and terminal/stage success definitions are not silently mixed.

## Main observer evidence

Use the existing versioned `observations.jsonl` schema described in
`benchmark/docs/numbering.md`. Every episode must identify its numbering version,
public or runtime task ID, start simulation time, observations and finish reason.
The existing `TaskRegistry` performs only the explicit public/runtime translation.
Phase evidence and raw physical predicates retain their original meaning.

```bash
python tools/score.py --suite main \
  --input /absolute/path/to/observer-events \
  --output /absolute/path/to/new-results
```

Use `--python /absolute/path/to/conda-env/bin/python` to select another interpreter.
The worker writes `scores.jsonl`, `launch.json`, `exit.json`, `scoring.log` and
`verification.json`. Inputs are not rewritten. The output directory must be new
and separate from input and scoring sources. Malformed, duplicate or empty inputs
fail without publishing a partial `scores.jsonl`.

For online use, `python/scoring.py:create_main(task, numbering_version)` returns
the original `TaskScorer`, with `start`, `update` and `finish` unchanged. Supply
physical observer events from the actual runtime; model-generated success flags
are not physical evidence. `main_registry().public_result(...)` provides the
unchanged public result mapping. Use one scoring suite per process.

The Conda Main simulation worker also installs a read-only auxiliary observer
through `portable/evaluation/stage_observer.py`. It calls the original physical
observer after every 2 ms physics step, samples the original geometric predicates
at their configured 20 Hz cadence, and saves `simulation/stage-score.json` plus
`simulation/observations.jsonl`. Replay that simulation directory with the command
above to compare the exact live scorer snapshot with independent CLI scoring.
The installed XR1 outcome runtime retains its original scoring imports; the
current phase core runs in a private import namespace from its unchanged locked
source bytes. The tap never advances physics or stops the episode. Its errors
produce `status: unavailable` and leave the original outcome result intact.

`outcome.json` is still the original terminal-only protocol. Its success rate and
the auxiliary phase scorer's success rate must be reported separately. The tap
does not capture the full 100 Hz motion-quality/recovery diagnostic pipeline and
does not certify policy or hardware acceptance. Stage budgets use the original
phase-completion policy, where those diagnostics do not change the score.

## Tac gripper observer evidence

```bash
python tools/score.py --suite tac --variant gripper \
  --input /absolute/path/to/gripper-observer-events \
  --output /absolute/path/to/new-gripper-results
```

Each `observations.jsonl` row uses the explicit public/runtime numbering boundary,
identifies `protocol: gripper-archive-phase-completion-v1-20261203`, and records the
original `observer_source_sha256` from `vendor/gripper/scorer-pins.json`. Every
physical observer event must include its increasing `scored_step`; the archive
finish reason is explicit. The original archive `stage_snapshot` finalizer is
loaded from the hash-verified original source, without importing the historical
queue, GPU scheduler or hard-coded deployment paths.

The result retains the original compact archive stage result under `result`,
plus public/runtime task identity and its rubric hash. The original archive
terminal verdict is a separate protocol and is not changed. This API cannot
produce physical predicates from action predictions or from a terminal verdict;
use observer evidence measured from the original physical runtime.

All 80 original gripper initial cases were independently bound to the original
public installer `task-assets.json` model/initial/seed pins. The original
observer, stage scorer and archive finalizer were run on one uncontrolled
physics step per case; new CLI results matched the original JSON in all 80
cases. Full native MuJoCo state bytes were unchanged around observer start/read.
The matching 80-case Wuji probe also checks state72 and original tactile shapes.
These tests validate case identity and physical measurement/scoring plumbing;
they do not execute a policy, SONIC settling, renderer or formal task trial.
See `validation/gripper-all80-cases.json`, `validation/wuji-all80-cases.json`,
`verify_gripper_cases.py` and `verify_cases.py` for their precise scope.

## Fivefinger live and lossless replay

The selected Conda environment needs the original ABI-compatible dependency pins:
MuJoCo 3.3.1, NumPy 2.2.5, SciPy 1.15.3 and zstandard 0.25.0. Install those through
the runtime setup workflow, then compile the unchanged native snapshot source
against **that environment's** MuJoCo headers and library:

```bash
/path/to/conda-env/bin/python -I -B extensions/scoring/build_native.py \
  --output /absolute/path/to/new-native-build

python tools/score.py --suite dex \
  --python /path/to/conda-env/bin/python \
  --native-library /absolute/path/to/new-native-build/libphysics_snapshot.so \
  --input /absolute/path/to/rollout --task S02 --trial 0 \
  --checkpoint checkpoint-name --output /absolute/path/to/new-results
```

For the Tac Wuji subset, select `--suite tac --variant fivefinger` with the same
explicit evidence contract. The build receipt pins source hash, binary hash,
compiler and MuJoCo ABI; the reader verifies it before loading an explicit library.
Compilation never happens implicitly while scoring and does not modify sources.

Expected evidence:

```text
rollout/
  outcome.json
  outcome_binding.json
  trajectory/
    manifest.json
    model.mjb
    physics-*.bin.zst
```

`create_live(task, model, data, output_dir, max_control_steps=9000)` preserves the
original `StageRuntime` API. Start after initialization; capture immediately
following **every** `mujoco.mj_step`; finish/finalize using the original lifecycle.
50 Hz sampled trajectories are not lossless physical-step evidence. Incomplete
archives return `needs_full_rate` with a null score, not a substituted terminal
score. Frozen task/model/initial-state/checkpoint bindings remain mandatory.

## Migration checks

```bash
python -I -B tests/test_scoring_portability.py

/path/to/conda-env/bin/python -I -B extensions/scoring/verify_physics.py \
  --scenes /absolute/path/to/installed-fivefinger-cpu/bundle \
  --native-library /absolute/path/to/native-build/libphysics_snapshot.so \
  --output /absolute/path/to/new-verification
```

The first command compares all 40 Main tasks across seven evidence scenarios
(280 exact baseline outputs), validates restored fivefinger source hashes and
checks all 32 completed-stage combinations. Baselines were generated from
unmodified commit `bbe7659c36217ceb8dddc7bd1b8e72df3f73090c`. Separate exact
baselines preserve CPython's pre-3.12 and newer float-summation behavior; scorer
changes are not hidden behind a loose numerical tolerance.

The optional physics command uses pinned scenes, two control ticks per S01–S04,
and compares the wrapper with the original physical observers. It checks lossless
native state/contact-force restoration and S01 live versus dense replay. It is
explicitly **synthetic physics validation**, not trained-model or task-success
acceptance. It does not run the Real software or connect to a robot.

A selected real-weight archive comparison is recorded in
`validation/gripper-archive-comparison.json`: original physical observers were
replayed on one pinned input per gripper task, then the exported events were
scored by the migrated entry point using the same Python 3.12.1 interpreter.
All four original compact stage results matched exactly, including success,
failure and the separate retained terminal REVIEW outcome. This is archived
physical-evidence parity, not new policy inference or complete suite acceptance.
