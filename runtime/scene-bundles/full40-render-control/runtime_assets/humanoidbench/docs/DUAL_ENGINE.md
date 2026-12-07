# MuJoCo 物理 + Isaac Sim 图像

## 源码参考

官方仓库：https://github.com/physical-superintelligence-lab/SIMPLE

本地下载：`third_party/SIMPLE`。参考提交：`6d10628794d9c7de4596b4f2afb2c054a637c2bc`。重点阅读 `src/simple/engines/isaacsim.py::sync_states`、`src/simple/engines/mujoco.py` 和 `src/simple/core/simulator.py`。参考的是解耦架构，本项目同步实现独立编写；没有安装 SIMPLE 的策略、WBC 或大型数据资产。SIMPLE 源文件的版权及 SPDX 声明保留在下载目录。

## 数据流

Blender 主模型 → MuJoCo MJCF（物理）及保留 Blender 材质的 USD（外观）→ `dual_render.usdc`（移除 PhysX 场景、关节、刚体、碰撞）→ MuJoCo 固定步长积分 → 刷新 forward kinematics → 同步全部 body 世界位姿 → Isaac RTX 渲染。

SIMPLE 按物体和关节名同步。本项目同步已求解的连杆世界位姿，因此无需另一套 Isaac articulation 动力学；门、抽屉、车轮、G1 躯干及 Dex3 手指均由同一 MuJoCo 状态驱动。USD 使用独立世界变换，保留 Blender 视觉偏移，避免嵌套变换被重复应用。Isaac timeline 保持停止，只调用应用/渲染更新，不调用 PhysX step。

机器人外观复用现有官方 G1/Dex3 模型的可视网格（排除碰撞网格）；机器人运动学和 43 个执行器不变。场景资产仍必须先在 Blender 创建。

## 使用

```bash
cd <LOCAL_WORKSTATION_PATH>
.venv/bin/python launch.py
.venv/bin/python -m humanoidbench view factory --backend dual --robot --task I09
# 更快的 RTX 实时预览
.isaac-venv/bin/python dual_engine_view.py office --task O10 --realtime
# 路径追踪渲染并验证
.isaac-venv/bin/python dual_engine_view.py office --robot --verify --render
```

默认暂停。面板按钮：T 门/物件；[ / ] 选择；O/P 开关；J/L/K/I/N/U 平移；Q/E 旋转；B 撤销；F5/F9 保存/恢复 MuJoCo 状态；空格运行/暂停；R 重置；1/2/3 总览及 Blender 原机位；F 聚焦；V 天花板。物件/门编辑为暂停态场景检查，不是机器人动作。任务会自动启用机器人。机器人未装平衡控制器，点击运行后可能倒下。

路径追踪优先质量，`--realtime` 优先速度。默认 30 Hz 目标渲染频率，MuJoCo 使用模型自身步长和累计余数分配子步；渲染过慢时仿真随之放慢，保持状态一致，不丢物理步。截图是静止状态多帧积累；不声称路径追踪实时达到 30 FPS。

## 修改与检查

```bash
# 主构建已自动刷新双引擎导出
.venv/bin/python tools/build_from_blender.py factory
# 仅重建渲染镜像（源 MJCF / native USD 已更新时）
.venv/bin/python tools/build_dual_render.py all
.venv/bin/python tools/validate_dual_engine.py
```

运行时检查 Blender、MJCF 和 native USD 的 SHA256，发现过期导出直接报错，防止不同版本混用。同步器为 `humanoidbench/dual_engine.py`，窗口为 `dual_engine_view.py`。`DualEngine.step(action)` 接受现有 MuJoCo 执行器动作；图像捕获由 Isaac 窗口入口完成。

验证涵盖四套场景、40 个场景/任务初态、门及物体编辑撤销、保存恢复、物理步进、USD 位姿及白板擦除可见性。GPU 验证另检查真实 Isaac 舞台的同步及渲染。当前布局结果见 `artifacts/task40_layout_revision/`。不包含自主策略成功率、任务奖励或新 WBC。
