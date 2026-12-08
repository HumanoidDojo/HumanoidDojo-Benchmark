# 2026-12-08 场景、显示、提示词与最终评分更新

本次更新保持 HF 提供场景／数据、GitHub 提供代码的分工。没有发布模型或控制器权重。

|范围|当前行为|发布位置|
|---|---|---|
|S04 初态|20 个槽位固定机器人基座 x=-1.16 m、y=0.85 m、yaw=0.8208443036561631 rad；保留原随机化和场景物体|HF `fivefinger-cpu-assets.tar.gz`，Git 下载哈希与任务清单|
|S01–S04 渲染|保留原始 RaytracedLighting 配置；首次注册或任务／频率配置切换后预热 32 帧，delta_time=0，不推进物理|Git 五指手持久渲染服务|
|公开 H06／内部 H05|仅该任务隐藏右侧书桌三本装饰书|Git 实时采集与回放；Isaac 原场景对应覆盖层保留|
|公开 H10／内部 H09|仅该任务隐藏左侧床头柜台灯|同上|
|手部摄像头|统一隐藏 `hb_d405_*` 外观，包括镜头、外壳、夹具和支架；当前三指手模型共 24 个几何体|Git 实时采集与回放|
|O04 文件盒、H03 平底锅|允许指定桌面上的其他物体间接／共同支撑；仍需目标区域、松手、稳定 1 秒|Git 最终评分实现及规则|
|H03 抓取历史|最终结果不再要求先完成锅把抓取历史门槛|Git 最终评分；阶段评分不变|
|公开 H07／内部 H06 提示词|读取资产清单原文，不再覆盖成 side table 指令|Git 采集程序和场景 worker|
|任务条件清单|44 个任务、141 个阶段，编号、英文提示词、阶段／最终条件、入池等细化判断|[交互清单](task-catalog/index.html)|

隐藏只改外观透明度或回放显示列表，不移除碰撞、摩擦、质量、相机节点或触觉。其他任务的书本和台灯仍显示。实时采集在输出目录保存 `live-visibility.json`，记录任务、隐藏对象以及物理参数校验值。

最终评分版本为 `humanoiddojo-outcome-only-40-v1-h03-o04-stable-table-20261208`。本轮只修改 H03/O04；其余 38 项最终规则保持原样，阶段评分保持原样。支撑判断要求物体最低碰撞点不低于桌面（2 mm 容差），并存在非机器人向上承托；浮空、落地、未松手、区域外或不稳定不因此成为成功。

## 安装与入口

按 [场景组装说明](SCENE-ASSET-INSTALLATION.md) 使用本提交中的清单重新下载／组装 `fivefinger-cpu`。旧工作目录不会自动迁移；不要把新包混装到旧目录。组装工具验证 HF 全文件内容及 Git 代码，重新生成组合后的运行清单。

主场景采集实现位于 `portable/xr1_h01/runtime-template/runtime/xr1-741/active/releases/outcome_compact_v2_20261202/collect_trial.py`；其初始化入口自动调用同目录 `simulation_visibility.py`。安装后的现有 XR-1 H01 入口同样使用该模块。其他模型集成应复用该采集入口，不复制旧的提示词覆盖逻辑。

安装后的 compact 轨迹可使用：

```bash
python /absolute/runtime/xr1-741/deployment/replay_compact.py \
  --input /absolute/episode/trajectory --output /absolute/new-replay
```

该入口读取完整原生状态归档，要求命名头部相机 `guobench_ego` 和 NVIDIA EGL；不调用策略、不推进物理。单独的 H01 `mujoco_replay.py` 也应用隐藏规则。它的 `--task-id` 参数是内部编号，默认 H01。

五指手持久渲染服务位于组装后 `fivefinger-render-control/bundle/python/training_render_server.py`，使用与原运行环境相同的依赖和 socket 协议：

```bash
python /absolute/fivefinger-render-control/bundle/python/training_render_server.py \
  --runtime-root /absolute/runtime/xr1-741/active \
  --scene-root /absolute/fivefinger-cpu/bundle \
  --socket /absolute/ipc/render.sock --output /absolute/render-log --gpu 0
```

`--bundle-root` 默认取脚本所在 bundle。该服务保留各任务的原始训练视角、曝光、灯光及材质配置，接收同步的 MuJoCo 状态；不是独立策略或训练命令。

## 验证范围

S04 全 20 组新初态经过 XML/MJB 恢复检查；书本／台灯任务范围、物理参数保持、H03/O04 支撑边界以及重新组装经过验证。两项隐藏短测为 H06、H10 各 10 秒，均未在短测内完成，不能视为完整 40 秒基准成功率。任务清单保留阶段资料的版本差异说明，不把旧阶段阈值资料冒充缺失版本的完整实现。

旧 HF 资产包中重复的评分 `package_manifest.json` 作为历史资产仍逐字校验；组装工具仅按 Git 清单中明确列出的原／新哈希覆盖该 JSON 元数据。没有重传或删除无关场景资产。
