> rc7 运行入口与已验收范围见 [最小训练与推理验收](../../docs/RUNTIME-ACCEPTANCE.md) 和 `resources/model-status.json`。下方保留模型方法/配方资料，不能据此扩大本轮验收结论。

> rc4 归档资料：下文保留父候选的操作与验收描述，不表示本方法目录具备相同运行能力。请先阅读[当前范围](../../docs/CURRENT-SCOPE.md)；以根 README 的入口说明为准。

# XR-1 训练方法与验收边界

本候选提供独立的 [安装、数据视图、训练与重载入口](../../portable/xr1/README.md)，只交付训练方法，不分发模型权重。

已在新隔离容器验证 H01 V4 全 50 条训练数据、34,322 帧、50 Hz、46 维状态、78 维动作；完成 8 卡 50 步全参数短训练、检查点保存、投影参数更新检查和独立重载，3 条真实观测的 50×78 动作块及反归一化均合法。证据见 本轮验收（父候选引用未随本包提供：`../../validation/release-xr1-training.json`）。

此结论仅覆盖 H01 诊断训练方法。40000 步配方尚未完整执行，其他任务、五指手和 XR-1 闭环未完成验收，不列为正式 baseline。

原始 `source-files.json`、`environment-record.json`、`recipe-index.json` 保留历史身份；旧 V3 配方未改名成 V4。新环境版本及兼容性补丁单独冻结。按原始哈希补齐的 20 个 datasets 工具源码保存在 portable/xr1/source-supplement 中，不修改原归档。

## H01/01 正式权重闭环复现

使用正式 checkpoint-40000、741场景及Isaac Sim渲染的单轮入口见 [复现指南](../../portable/xr1_h01/README.md)。此入口的权重和范围独立于上述50步训练诊断，结果仅代表冻结H01/01样例。
