> rc4 归档资料：下文保留父候选的操作与验收描述，不表示本方法目录具备相同运行能力。请先阅读[当前范围](CURRENT-SCOPE.md)；以根 README 的入口说明为准。

# 许可材料核对记录

本轮做的是包内文件与来源材料核对，不是对所有代码、数据、资产和权重作统一授权结论。根目录 MIT 仅适用于仓库所有者有权授权的部分，详细边界见 [THIRD_PARTY.md](../THIRD_PARTY.md)。

|范围|本轮检查|剩余材料|
|---|---|---|
|归档源码|许可清单中的 30 个文件全部存在，SHA256 与封存清单一致|上游声明、修改记录与分发范围仍按组件核对；文件存在不等于审查全部通过|
|随包二进制依赖|检查 20 个 wheel 的 METADATA 和许可/NOTICE 成员|PyAV 捆绑动态库及其他二进制组件的配套材料仍需核对|
|ANTLR runtime|wheel 内没有独立许可文件，但 vendor 目录保存原始许可及来源哈希|使用该附带许可材料，不把 wheel 元信息当成完整替代|
|PyOpenGL 3.1.10|已从固定版本 PyPI 源码包补齐 license.txt、freeglut/gle 许可，源码包 SHA256 已校验|材料位于 `third_party/pyopengl-3.1.10/`；冻结 wheel 未修改|
|模型基础权重|仅有来源、版本、下载与校验清单，权重本体不随包分发|特别是 Psi0 所选上游权重缺明确许可材料，不能假定根 MIT 覆盖|
|数据、场景、机器人/物体资产|保留现有来源清单和原文件|数据授权、资产逐项来源与再分发边界仍待确认|

源码许可索引：[license-files.json](../benchmark/manifests/license-files.json)。新增 wheel 依据：[CPU wheel](../portable/psi0/wheels-manifest.json)、[GPU wheel](../portable/psi0/gpu/wheels-manifest.json)、ANTLR 许可来源（父候选引用未随本包提供：`../portable/psi0/gpu/vendor/LICENSE-SOURCES.json`）。

因此，本包是完整的技术审阅候选，尚不能标注“全部第三方分发审查完成”。正式公开前应补齐待办材料，或明确缩减相应分发范围；不要删除原许可证，也不要擅自给第三方资源重新授权。

PyOpenGL 材料来自 [PyPI 3.1.10 固定版本清单](https://pypi.org/pypi/PyOpenGL/3.1.10/json)，下载身份和许可文件哈希见 `third_party/pyopengl-3.1.10/SOURCES.json`。此补齐不替代其余第三方资产的来源与分发审查。

## 0.1.0rc2 场景来源补充

本次从三个无权重场景包提取并逐文件 SHA256 核对 34 份许可证/署名副本，保存于 `third_party/scene-notices/`，清单为 `resources/asset-notices.json`。其中包含 Unitree、RoboCasa、ReplicaCAD、Hunyuan3D、NVIDIA/IPD、SIMPLE、DexTaG、robosuite 与 GR00T WBC 等文件标签；这只证明包内存在对应声明，不能据此把整个场景统一标为某个许可。原件未修改。

`resources/asset-origin-evidence.json` 按内容哈希去重，记录来源证据及覆盖范围缺口。维护者当前没有额外的逐资产来源清单。尚需把机器人、物体、纹理与具体来源/条款对应起来；确认前不自动修改 LICENSE 或公开资源权限。

数据方面，维护者确认 HumanoidLab/HumanoidDojo 为团队上传，可下载和训练；进一步修改/再分发范围和许可证标识仍未提供。该事实记录在 `resources/redistribution-status.json`，不扩展为未经确认的许可。

## 2026-12-06 资产审阅候选 rc3

当前交付候选为 `HumanoidDojo-asset-review-rc3-20261206`，CLI 仍为 `0.1.0rc2`。机器人、零售、椅子及总盘点材料已整合；详见[本轮补充及未完成项](ASSET-REVIEW-STATUS.md)。旧验收记录保留原身份。本轮没有上传、推送、发布或扩大运行验证范围。
