# Acceptance tools

These are measurement tools for maintainers. They do not replace `evaluate.py run`, weaken its task limits, or establish task success from a successful process exit.

`restore_cached_scene.py` reconstructs a pinned scene delivery from available archives/caches. It verifies every file; `--allow-partial` leaves an explicit partial receipt when external archival files are absent. It never approves an old asset variant by filename alone.

`render_one_frame.py` loads the original scene/reset/controller and opens the original Isaac camera before the original 1,000-step preparation, matching `collect_trial`. It requests one real PathTracing frame and records the original settings, source hashes and physical input hashes. Independent renderer controls must use fresh processes and separate output directories. This is not a closed-loop episode.

For the split RTX/A800 acceptance topology, `remote_policy.py prepare` creates a private job from an exported native checkpoint. The `before` case uses the original worker/adapter with absolute path literals relocated; `after` uses the current worker. Model computation and checkpoint values remain intact. `run` refuses an occupied reserved GPU, and `stop` checks process identity. Always coordinate the GPU window before `run`.

OpenSSH StreamLocal forwarding carries the original `policy_api` packet bytes. `run_forwarded_episode.py` then uses a completed immutable preflight request, the remote job's launch receipt and the forwarded socket. It keeps the original 180-second limit, 50 Hz control, 500 Hz physics, renderer profile, original stopping authority and scoring inputs. An explicitly recorded outer wall timeout accommodates transport overhead. Both policy-source cases use the same checkpoint, native environment, physical/renderer sources and transport. This is not historical Docker-stack equivalence or a performance/paper SR baseline.

After each episode, replay its actual stage observations with the ordinary scorer:

```bash
/path/to/eval-sim/bin/python -B tools/score.py --suite main --task H10 \
  --input /path/to/episode/simulation --output /path/to/episode/replayed-main-score
```

Summarize a completed source pair without conflating execution and task success:

```bash
/path/to/eval-sim/bin/python -B portable/evaluation/acceptance/compare_closed_loop.py \
  --before /path/to/original-policy-episode --after /path/to/current-policy-episode \
  --output /path/to/comparison.json
```

The summary preserves original task failures, auxiliary phase results, independent CLI replay equality and raw first-RGB/state/action differences. Native PathTracing inputs may differ across processes; a separate fixed-recorded-input forward comparison is needed to isolate adapter changes. Never infer pixel/trajectory bitwise equivalence from matching terminal scores.

`replay_recorded_policy.py` audits every retained RGB PNG, state, action, seed and policy step, checks the independently saved first NPZ packet, and reproduces the complete original episode seed stream. It loads RGB PNGs directly without conversion, resize or video reconstruction. With `--socket`, it sends one reset followed by every recorded observation in order to an already prepared native worker, saves all returned action chunks, and compares them with the original chunks. Keep each model version in an independent worker and preserve its original environment/checkpoint; reserve its GPU before launching it.

```bash
/path/to/eval-sim/bin/python -B portable/evaluation/acceptance/replay_recorded_policy.py \
  --simulation /path/to/original-episode/simulation --expected-calls 900 \
  --output /path/to/input-audit.json
/path/to/model/bin/python -I -B portable/evaluation/acceptance/replay_recorded_policy.py \
  --simulation /path/to/original-episode/simulation --expected-calls 900 \
  --socket /path/to/native-policy.sock --output /path/to/new-replay-directory
```

This isolates conditional inference over the entire observed input history. Exact replay does not establish equal independently rendered observations, physical trajectories or closed-loop phase scores. The retained PNG/NPZ arrays are lossless semantic observations; they are not an archive of the original serialized wire packets.

For a separate wire-level diagnostic, `packet_capture.py --listen PROXY.sock --upstream ORIGINAL.sock --output NEW_DIRECTORY` transparently forwards and retains the original eight-byte length header and complete payload without decoding or re-encoding it. Wait for `NEW_DIRECTORY/ready.json` before connecting a client. The final `capture.json`, `frames.jsonl` and `.packet` files retain completion/errors, sequence numbers and full-frame SHA256 values. The proxy is optional and must be recorded as an additional acceptance transport; it is not silently inserted into normal evaluation.

`run_concurrent_pair.py` can supervise two independent original episodes after their native workers are ready and two GPU windows have been explicitly reserved. Both receive the same immutable 9,000-control-step request and selected Isaac interpreter, while each has its own receipt, forwarded socket, renderer/simulation processes, output and caches. It adds no simulation barrier and changes no original profile, warmup or limit. `pair.json` records process identities, launch/exit observations, cleanup and the concurrent topology. `gpu-memory.jsonl` records read-only GPU memory samples at nominal one-second intervals; reported peaks are observed sample maxima and may miss shorter peaks. A side that finishes naturally leaves the other side running alone, so the report does not claim constant dual concurrency throughout the episode. A failure, detected OOM or interruption cleans only verified owned processes. This topology is a separately identified functional acceptance run, not a performance baseline or evidence of identical independently rendered pixels.

`package_verified_runtime.py` prepares explicitly project-derived wheels from an installed working runtime; it never uploads them or represents them as upstream wheels. Every retained Python/native-library/license file is checked against its source. The resulting distribution must pass a clean installation and controller comparison before a source lock is accepted. `probe_cpu_runtime.py` performs the latter 1,000-step check against an existing immutable reset, without rendering or task scoring. Public installation uses `tools/setup_evaluation.py sim --sim-runtime ...`; see the verified simulator profile for its pinned artifact.
