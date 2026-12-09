# December 8, 2026 Runtime, Visibility, Prompt, and Scoring Updates

This update keeps scene/dataset payloads on Hugging Face (`scenes/v1.0/`) and runtime logic in GitHub without redistributing model or controller weights.

| Scope | Behavior | Location |
| :--- | :--- | :--- |
| `S04` Initial States | Fixes robot base pose across all 20 slots (`x = -1.16 m`, `y = 0.85 m`, `yaw = 0.8208443036561631 rad`) while preserving object randomization | HF `fivefinger-cpu-assets.tar.gz` & Git manifests |
| `S01–S04` Warmup | Preserves `RaytracedLighting` profile and runs a 32-frame renderer warmup (`delta_time = 0`, no physics step) on registration or task/rate switch | Git persistent five-finger render server |
| Public `H06` | Hides three decorative desk books visually for `H06` only (physics/collision unchanged) | Git live rollout collector & replay |
| Public `H10` | Hides left nightstand lamp visually for `H10` only (physics/collision unchanged) | Git live rollout collector & replay |
| Wrist Camera Meshes | Hides 24 visual `hb_d405_*` housing/mount geoms on Dex3-1 models without altering sensors or collisions | Git live rollout collector & replay |
| `O04` & `H03` Support | Allows indirect/shared support via objects resting on the target tabletop while still requiring target zone, release, and 1 s stability | Git terminal outcome scorer |
| `H03` Handle Gate | Removes historical handle-grasp prerequisite from terminal outcome check (stage rubric unchanged) | Git terminal outcome scorer |
| Public `H07` Prompt | Reads canonical prompt directly from the asset manifest without legacy side-table override | Git rollout collector & scene worker |
| Condition Catalog | Interactive 44-task / 141-stage condition reference | [`docs/task-catalog/index.html`](task-catalog/index.html) |

Visual hiding modifies transparency/display lists only and writes `live-visibility.json` with physics integrity checksums; collisions, friction, masses, cameras, and tactile arrays remain unchanged. Terminal outcome scoring is versioned as `humanoiddojo-outcome-only-40-v1-h03-o04-stable-table-20261208`.

## Re-Assembly & Entrypoints

Re-assemble `fivefinger-cpu` into a fresh directory following [`SCENE-ASSET-INSTALLATION.md`](SCENE-ASSET-INSTALLATION.md).

- **Compact Trajectory Replay**:
  ```bash
  python /absolute/runtime/xr1-741/deployment/replay_compact.py     --input /absolute/episode/trajectory --output /absolute/new-replay
  ```
- **Five-Finger Persistent Render Server**:
  ```bash
  python /absolute/fivefinger-render-control/bundle/python/training_render_server.py     --runtime-root /absolute/runtime/xr1-741/active     --scene-root /absolute/fivefinger-cpu/bundle     --socket /absolute/ipc/render.sock --output /absolute/render-log --gpu 0
  ```
