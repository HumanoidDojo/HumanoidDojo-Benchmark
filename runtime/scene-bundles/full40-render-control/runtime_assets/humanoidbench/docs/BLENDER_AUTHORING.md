# Blender 主模型工作流

`source/blender_master/<scene>.blend` 是四套场景唯一的可编辑主模型。材质、布局、刚体归属、关节、碰撞和机械接触排除规则均先写入 Blender，再分别导出 MuJoCo 与原生 Isaac Sim。禁止只改某一个引擎的生成文件来完成场景修改。

## 编辑和构建

1. 编辑主 `.blend`，保留对象的 `sim_body`、`task_instance` / `hb_body_id`、`sim_joint` 属性。住宅的 `hb_seed` 包含继承并校核的碰撞、质量、惯量、关节与 site 定义。新机构需在主文件中明确配置，不能只添加视觉网格。
2. 对于继承碰撞参数的住宅对象，修改尺寸、分件时同时调整主文件中的 `hb_seed.collisions`；不能假定所有历史碰撞会自动随视觉网格重建。商业场景由作者网格的局部包围盒生成分件碰撞，曲面细节为物理近似。
3. 运行：

```bash
cd <LOCAL_WORKSTATION_PATH>
.venv/bin/python tools/build_from_blender.py all --render
.venv/bin/python tools/blender_pipeline/validate_alignment.py
```

只重建一套可将 `all` 改为 `office`、`retail`、`factory`、`reference_apartment`。纯几何改动、确认材质未变时可加 `--skip-bake`。

## 数据流

- Blender → `scenes/<scene>/scene.xml`、交互目录及 OBJ 网格；G1 使用冻结机器人资源追加，不从场景桥接程序复制状态。
- Blender → `isaac_assets/<scene>/authored.usdc` 与 `authoring_manifest.json`。
- 同一 authoring manifest → `native.usdc`：保留材质的独立 PhysX 可选版本。
- `native.usdc` → `dual_render.usdc`：移除 PhysX，只保留外观；默认双引擎入口同步 MuJoCo body 位姿。详见 [双引擎流程](DUAL_ENGINE.md)。
- Blender 节点烘焙底色/法线、源灯光参数 → 两端可支持的材质。MuJoCo 与 RTX 的光照、反射和接触求解不同，同源不等于像素级或逐步动力学一致。

`authoring_manifest.json` 和 `native_interactions.json` 保存主 `.blend` 的 SHA-256。验证器检查主文件哈希、初始世界位姿、共同碰撞数量、MuJoCo 有限步进和 G1 执行器。Isaac 交互检查通过 `isaac_native_view.py <scene> --verify` 独立运行；该检查不代表机器人任务成功或所有机构完整行程均已验收。

## 本次作者改动

- 办公室左侧柜使用两扇独立铰链门，同步保留第二组柜门和原交互物件。
- 工厂纸箱、料盒移除提手；三个货架共有 60 个占用箱位，其中保留原任务纸箱。新增 58 个无把手库存箱。
- 三层零件架改成单层陈列台：18 个料盒排列在同一台面高度，保留 216 个独立零件。
- 补齐住宅原有物理目录中缺失的视觉部件；把复合关节拆成 Blender 中明确的串联部件。
- 门扇在主文件中补足安装间隙；淋浴门使用分离滑轨，水槽柜门留出约 12 mm 离地间隙，并配置铰链载体质量。机构与自身固定外壳的接触排除规则统一写入主文件并导出到两端。
- 烤箱旋钮统一采用 150° 行程，避开原始 210° 范围在 PhysX 中的角度截断。水龙头串联载体的质量与质心也在 Blender 中显式定义。
- MuJoCo 会焊接无关节子部件；PhysX 使用固定约束，并排除同一焊接组件的内部自接触。门框、地板等外部接触继续保留。

`author_master.py`、`capture_legacy_metadata.py` 是首次迁移工具，读取 `models/` 与 `source/migration_baseline/`，不用于正常重建，否则会覆盖之后的手工编辑。原始交付文件保留为来源证据。退役桥接代码与 USD 保存为离线历史压缩包，活动入口只使用同源模型。

## 住宅光照校准

参考公寓在主 `.blend` 的 `hb_render_calibration` 中保存后端光照换算。MuJoCo 降低相机直射光、顶光和镜面高光，同时保留柔和环境光。Isaac 从 Blender World 提取打包 HDR 环境贴图、读取源灯光，再按住宅配置换算强度。

Isaac 5.1 的 OCIO Gamma 着色器有向量条件编译兼容问题，因此 `bake_isaac_agx.py` 将 Blender 的 AgX、Medium High Contrast 和源曝光烘焙成带对数输入映射的 65³ 显示 LUT；运行时由 RTX 原生 OCIO 应用，不是截图后处理。配置、源 LUT 和 HDR 保存在 `source/blender_master/`。重建会刷新显示 LUT，需要 `requirements.txt` 中的 OpenColorIO。两套住宅现在共用相同源色彩配置；若以后各自改成不同配置，构建器会提示拆分 LUT，避免静默使用错误配置。


## 2026-10-26 task layout revision

The four saved masters include the requested task-edge placement, hollow bowl/mug,
unified recessed-grip office baskets, open upper file storage, bedroom toy collection,
and pallet/workstation cart layouts. Original masters are backed up in
`source/history/task40_layout_20261026/`.

Task robot starts are now authored in scene property `hb_task40_robot_spawns` and
exported in `task40_authoring.json`. `tasks.apply_reset` applies these starts in all
task viewers; `TaskController.initialize` respects them instead of choosing a closer
position behind a table. H09 uses `$toy_target` so its destination remains in the bedroom.

Geometry-only revisions reused existing material bakes. Hidden collision-only meshes
are tagged `hb_collision_only`; export excludes them from render meshes while preserving
the hollow bowl/cup collision shells. Source Blender, native USD, render-only USD, MJCF,
and G1 MJCF were rebuilt together.

Review: `artifacts/task40_layout_revision/index.html`. Validation covers 40 authored
initial states and 0.3 seconds of real MuJoCo settling with WBC balance, plus source hash,
pose/collider parity and 40 Isaac state-sync renders. The 2 mm contact threshold excludes
normal ankle/floor support and robot self contacts. Fixed-to-fixed assembly overlaps are
not covered by this dynamic contact audit. This is not evidence of task execution success.

Recheck current saved masters:

```bash
.venv/bin/python tools/build_from_blender.py all --skip-bake
.venv/bin/python tools/verify_task40_layout.py
.isaac-venv/bin/python tools/render_task40_layout_isaac.py
.venv/bin/python tools/report_task40_layout.py
```

Do not re-run old migration/author_task40 tools over these masters. Revision tools are
retained as a record of source edits; the saved masters are authoritative. The factory
display parts were physically settled during authoring and their poses saved back into
Blender before final exports. No task objects are teleported during control execution.
