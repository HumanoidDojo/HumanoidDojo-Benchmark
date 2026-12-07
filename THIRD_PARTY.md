> rc6 新增：固定上游源码重建与 8 个本地覆盖文件；来源、排除和修改在 `portable/psi0/source-reconstruction/source-manifest.json`。新构建依赖许可保留于 `portable/psi0/dependency-build/licenses/`。本轮未确认全部第三方资源的分发权利。

> rc4 归档资料：下文保留父候选的操作与验收描述，不表示本方法目录具备相同运行能力。请先阅读[当前范围](docs/CURRENT-SCOPE.md)；以根 README 的入口说明为准。

# 第三方来源与许可

2026-12-06 候选核对记录见 [LICENSE-REVIEW.md](docs/LICENSE-REVIEW.md)：30 个许可文件已校验，20 个 wheel 已盘点；PyOpenGL 许可文本、二进制捆绑组件及资源分发材料仍有待办。本包用于审阅，不表示全部分发授权已经确认。

根目录 LICENSE 保留仓库所有者原有 MIT 许可证。它适用于所有者拥有权利的原创仓库代码，不替换第三方目录中的许可证，也不自动给数据、场景资产或模型权重授予 MIT 权利。

上游 LICENSE、NOTICE、文件头和模型使用限制按来源保留。详细索引见 [许可文件清单](benchmark/manifests/license-files.json)，源码版本与原始快照标识见 [源码版本](benchmark/manifests/source-versions.json)，基础权重获取说明见 [权重文档](benchmark/docs/weights.md)。用户需按所用组件的原始许可使用；本提交不声称已经完成全部第三方资产的分发授权审查。

模型来源包括 Psi0、XR-1、pi05/OpenPI、NVIDIA Isaac-GR00T、FastWAM、StarVLA、OpenWAM、Xiaomi-Robotics-1 及其嵌套依赖。场景/仿真代码还包含 robosuite、RoboCasa 相关实现及 SONIC 相关实现。它们的来源快照不是当前上游 main，也不代表所有模型都支持所有任务。

Psi0 独立转换入口额外包含 PyAV 16.0.1 的 CPU wheel，包元信息声明 `BSD-3-Clause`，其原有许可和作者文件保留在 wheel 的 `av-16.0.1.dist-info/licenses/` 内。版本、文件大小与校验值见 [wheel 清单](portable/psi0/wheels-manifest.json)。二进制包内的第三方动态库仍适用各自许可，不能把 PyAV 的许可声明视为全部捆绑组件的许可；正式发布前仍需完成二进制组件的分发材料核对。

公开导出移除了本地安装回执、在线调度状态和节点配置，对实际部署地址及令牌样式内容作了处理。修改/排除的文件与原哈希在 [公开导出记录](benchmark/manifests/public-export.json) 中。历史绝对路径仍作为来源信息保留；训练和闭环执行的移植工作见 [复现缺口](benchmark/docs/release-readiness.md)。场景、初态、评分核心和归档训练配方字节保持不变。

Psi0 GPU 环境的 138 个安装包由独立的 [下载来源](portable/psi0/gpu/wheel-origins.json) 和 [校验清单](portable/psi0/gpu/wheels-manifest.json) 固定，大型安装包由使用者按清单下载。仓库额外保存 3 个从源码构建的 wheel：LeRobot 0.3.3（固定提交，Apache-2.0）、evdev 1.6.1（BSD）和 ANTLR Python runtime 4.9.3（BSD）。前两者的许可保留于 wheel 内；ANTLR 的原始许可另存于 ANTLR4-LICENSE.txt（父候选引用未随本包提供：`portable/psi0/gpu/vendor/ANTLR4-LICENSE.txt`），来源与校验值见同目录 `LICENSE-SOURCES.json`。这些许可声明来自各组件的元信息和许可文件，不替换第三方许可。

Psi0 与 CLIP 权重的精确来源、版本、下载方法及全文件校验已列于 [独立权重说明](portable/psi0/weights/README.md)。权重不随仓库分发；根 MIT 许可证不自动适用于权重，权重再分发许可仍待核验。

## XR-1 源码补充与安装材料

`portable/xr1/source-supplement/` 是按归档上游哈希补齐的 XR-1 数据工具源码，适用 `benchmark/sources/models/XR-1/source/LICENSE`，不是以项目 MIT 重新授权。新适配器改动和上游文件分别记录。Python、CUDA 与 FFmpeg 安装材料仅列来源、版本及校验，不随本候选分发；其许可和二进制分发条件仍适用于安装镜像，技术安装通过不等于镜像获得统一分发授权。

## 2026-12-06 资产审阅候选 rc3

当前交付候选为 `HumanoidDojo-asset-review-rc3-20261206`，CLI 仍为 `0.1.0rc2`。机器人、零售、椅子及总盘点材料已整合；详见[本轮补充及未完成项](docs/ASSET-REVIEW-STATUS.md)。旧验收记录保留原身份。本轮没有上传、推送、发布或扩大运行验证范围。


## rc7 运行源码与资产说明

`portable/native/sources/` 保存 FastWAM、GR00T、小米的逐文件固定快照；第三方许可证保留在各源码目录，不能用主包 MIT 许可替代。对应依赖环境、基础权重、Cosmos/Wan/Qwen 及二进制均由使用者自行按原条款取得，本包不附带。

场景包托管于 `HumanoidLab/HumanoidDojo-Scenes`（`scenes/v1.0/`），采用组件级混合许可（原创场景、配置与脚本为 Apache-2.0，第三方资产保留各自原许可），不能把整个资产包统一授权为 MIT；相关资产核查说明见 `docs/asset-license-review/`。

v1.1 将场景资源保留在 HF 的 `scenes/v1.1/`，运行代码和配置迁入 Git 的 `runtime/scene-bundles/`，原许可证和声明随对应内容保留。上文的 v1.0 路径为历史交付位置；历史版本的固定引用见 `resources/legacy/`。本次拆分不改变任何组件的授权范围。

## 办公椅与地面最新核查状态

Limestone 1 的历史标准 CC0 依据已补强，保留高分辨率文件历史身份及网站条款限度；Wilkhahn AT 的公开再分发授权仍待补齐。详见[证据更新](docs/asset-license-review/CHAIR-FLOOR-UPDATE.md)及[机器可读状态](docs/asset-license-review/CHAIR-FLOOR-STATUS.json)。历史草稿中尚未补入本次证据的地面描述以此更新为准。

## 办公椅外部依赖方案

已选择厂商自行获取方案；[获取说明](docs/asset-license-review/OFFICE-CHAIR-ACQUISITION.md)和[策略](resources/office-chair-external-dependency.json)记录当前状态。旧 full40 归档已在候选下载入口禁用，现有远端载荷尚未拆除；本地装配流程尚未验收。该变更不表示厂商已授权，也不表示旧历史归档可直接公开。

## 741 H01/01 复现入口

`portable/xr1_h01/`保存741验证快照的运行代码、配置及移植启动器；`source-provenance.json`记录搬迁前的文件身份，原许可证和文件头保留。XR-1、robosuite、HumanoidBench、SONIC等第三方代码仍适用各自原许可。Hugging Face场景资产和外部权重不因本入口而被重新授权为MIT。Isaac Sim由使用者按NVIDIA条款另行安装，Docker镜像仅提供构建配方。
