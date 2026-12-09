# Robot and Dexterous-Hand Asset License Audit

Verification of the 6 pinned upstream robot/hand repositories and 99 delivered robot files across the HumanoidDojo scene bundles (`97` exact upstream Git blob matches + `2` documented Wuji Hand MJCF visual `rgba` diffs in `docs/robot-modifications/`):

| Component | Upstream License | Audit Result |
| :--- | :--- | :--- |
| `unitree_ros` (G1 & Dex3-1) | `BSD-3-Clause` | License and link/hand STL meshes verified against pinned commit `7d6075f7f58588b189b940130e3edab3c839b2df` |
| `unitree_mujoco` | `BSD-3-Clause` | Exact upstream `LICENSE` preserved (`4134cb5dc7ff1ba7f484deda48b5274b58694519`) |
| `OpenTeleVision / AMO` | `Apache-2.0` | Upstream `LICENSE` and `Apache-2.0.txt` preserved (`34caaf943660e6f9420e35f64e86dd56fb51dd0e`), modification record in `resources/amo-recorded-modifications.json` |
| `robosuite_models` | `MIT` | Repository-specific `LICENSE` preserved (`2d63a6b4319bda772420daf10594ce0de5bd793d`) |
| `DexTaG` | `MIT` | License, tactile layout, pixel mapping, and URDF verified (`b4f5fd0f443969c02c1d6cde86de09c487d163b2`) |
| `wuji-description` | `MIT` | Upstream `LICENSE` preserved (`ffeb47f18545e135abba4386ff745c940cb8ce28`); 42 visual `rgba` adjustments per hand XML documented in `resources/wuji-modifications.json` |

Full file-level bindings and upstream URLs are recorded in `resources/robot-license-sources.json` and `resources/robot-file-bindings.json`, with license texts stored under `third_party/robot-notices/`.

## Upstream License Links

- [`unitree_ros` LICENSE](https://raw.githubusercontent.com/unitreerobotics/unitree_ros/7d6075f7f58588b189b940130e3edab3c839b2df/LICENSE)
- [`OpenTeleVision/AMO` LICENSE](https://raw.githubusercontent.com/OpenTeleVision/AMO/34caaf943660e6f9420e35f64e86dd56fb51dd0e/LICENSE)
- [`unitree_mujoco` LICENSE](https://raw.githubusercontent.com/unitreerobotics/unitree_mujoco/4134cb5dc7ff1ba7f484deda48b5274b58694519/LICENSE)
- [`robosuite_models` LICENSE](https://raw.githubusercontent.com/ARISE-Initiative/robosuite_models/2d63a6b4319bda772420daf10594ce0de5bd793d/LICENSE)
- [`DexTaG` LICENSE](https://raw.githubusercontent.com/UMass-Embodied-AGI/DexTaG/b4f5fd0f443969c02c1d6cde86de09c487d163b2/LICENSE)
- [`wuji-description` LICENSE](https://raw.githubusercontent.com/wuji-technology/wuji-description/ffeb47f18545e135abba4386ff745c940cb8ce28/LICENSE)
- [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0.txt)
