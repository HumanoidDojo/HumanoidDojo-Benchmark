> rc4 归档资料：下文保留父候选的操作与验收描述，不表示本方法目录具备相同运行能力。请先阅读[当前范围](../../docs/CURRENT-SCOPE.md)；以根 README 的入口说明为准。

# 训练配方、转换器和适配器

本版公开编号已迁移到 `user-reordered-20261128-v2`。下文来源路径、原始配方和规则证据仍保留运行编号；公开任务以 `public/tasks.json` 为准，接口说明见 [编号迁移协议](numbering.md)。

配方来源是服务器的实际 plan/config；整理不改变训练超参数。每个配方含源文件哈希。`REQUIRES_BINDING:` 表示原绝对路径尚未移植，不能直接执行。`models` 未列出的模型不视为该场景已支持。

## 场景与专项入口

| 配方 | 模型 | 来源 |
| --- | --- | --- |
| apartment_v3_7models_20261130 | Psi0, XR1, FastWAM, pi05, GR00T, StarVLA, XiaomiXR1 | sources/training/apartment_v3_7models_20261130/plan.json（父候选引用未随本包提供：`../sources/training/apartment_v3_7models_20261130/plan.json`） |
| dex_fivefinger_newS01_20261203 | Psi0, XR1 | sources/training/dex_fivefinger_newS01_20261203/plan.json（父候选引用未随本包提供：`../sources/training/dex_fivefinger_newS01_20261203/plan.json`） |
| fixed_lane_profiles_20261202 | Psi0, XR1 | sources/training/fixed_lane_profiles_20261202/plan.json（父候选引用未随本包提供：`../sources/training/fixed_lane_profiles_20261202/plan.json`） |
| gripper_fourmodel_smoke_20261202 | Psi0, XR1 | sources/training/gripper_fourmodel_smoke_20261202/plan.json（父候选引用未随本包提供：`../sources/training/gripper_fourmodel_smoke_20261202/plan.json`） |
| industry_v3_7models_20261201 | Psi0, XR1, pi05, GR00T, FastWAM, XiaomiXR1 | sources/training/industry_v3_7models_20261201/plan.json（父候选引用未随本包提供：`../sources/training/industry_v3_7models_20261201/plan.json`） |
| office_v3_7models_20261201 | Psi0, XR1, pi05, GR00T, FastWAM, XiaomiXR1 | sources/training/office_v3_7models_20261201/plan.json（父候选引用未随本包提供：`../sources/training/office_v3_7models_20261201/plan.json`） |
| realrobot_v3_maching_20261202 | GR00T, Psi0 | sources/training/realrobot_v3_maching_20261202/plan.json（父候选引用未随本包提供：`../sources/training/realrobot_v3_maching_20261202/plan.json`） |
| retail_v3_6models_20261202 | Psi0, XR1, pi05, GR00T, FastWAM, XiaomiXR1 | sources/training/retail_v3_6models_20261202/plan.json（父候选引用未随本包提供：`../sources/training/retail_v3_6models_20261202/plan.json`） |

## Apartment 主配方摘要

其余场景和专项以各自 JSON 为准，不能从此表继承维度、帧率或触觉开关。

| 模型 | 帧率 | state/action | horizon | global batch | 学习率 | 范围 |
| --- | ---: | --- | ---: | ---: | --- | --- |
| Psi0 | 30 | 45/80 | 30 | 128 | 0.0001 | action_header |
| XR1 | 50 | 46/78 | 30 | 128 | 0.0001 | full_model |
| FastWAM | 50 | 43/78 | 32 | 128 | 0.0001 | native_video_action_policy |
| pi05 | 50 | 80/80 | 16 | 128 | 5e-05 | full_model |
| GR00T | 50 | 132/132 | 40 | 128 | 0.0001 | full_model |
| StarVLA | 50 | 43/78 | 16 | 128 | 1e-05 | full_model |
| XiaomiXR1 | 30 | 60/80 | 30 | 64 | 需查生成配置 | full_model |

主计划 steps=40000、seed=292285、每实验 8 GPU。GR00T 的原始 state/action 是 46/78，模型侧 padding 为 132/132；micro batch 4、梯度累积 4。小米原始 state/action 为 43/78，模型侧 60/80，全局 batch 64。FastWAM 还使用 stride=5、有效采样 10 Hz、33 个采样帧和 9 个视频帧。

## 已归档的实现

组件逐文件索引见 `manifests/training-components.json`，包含 SHA-256。常规作业保留 `prepare_*`、`joint_train.py`、`h01_training.py`、各模型 `*_entry.py` 及启动脚本；统计、归一化、training_data.yaml 单独从 assets 补充拉取。

- 五指手新版 S01：`dex_fivefinger_newS01_20261203`，保留 psi/xr1 实现、deployment 配置与数据审计。
- 夹爪：`gripper_fourmodel_smoke_20261202`，保留专项实现和原始模式标签，smoke 不等于正式实验。
- 真机：`realrobot_v3_maching_20261202`，保留 GR00T/Psi0 的计划与转换入口。
- 新 post-DiT 触觉：`psi0_xr1_bench2dex_smoke_20261204`，同时保留 smoke、overlay 和正式 `formal_runs/*/config.json` / launch_manifest；两类配置不混用。
- OpenWAM：历史入口与源码已收集，不能从历史脚本推定当前四大场景已有正式训练配方。

## 后续复现次序

1. 以正式 Dataset.v3 发布清单选定原始 episode 和 split。
2. 固定一种模型的输入字段、时间对齐、图像流、触觉开关与控制表示。
3. 在该模型新环境中运行对应转换器，产物记录原始清单哈希、转换器哈希和统计文件哈希。
4. 将原路径显式绑定到 `/data`、`/weights`、`/src`、`/output`；任何缺失必须报错。
5. 先验证一个 batch 的形状/单位/时间索引，再进行短训，记录 loss、有效 batch 与保存/重载结果。
6. 最后才启动正式配方，固定代码、数据、权重、镜像和规则版本。

当前完成到配方与源码归档、CPU 评分/场景检查；没有运行数据转换或 GPU 训练。历史统计必须和所发布数据匹配，不能仅因文件存在就复用。
