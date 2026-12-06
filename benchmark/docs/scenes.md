> rc4 归档资料：下文保留父候选的操作与验收描述，不表示本方法目录具备相同运行能力。请先阅读[当前范围](../../docs/CURRENT-SCOPE.md)；以根 README 的入口说明为准。

# 场景、初态和资产清单

本版公开编号已迁移到 `user-reordered-20261128-v2`。下文来源路径、原始配方和规则证据仍保留运行编号；公开任务以 `public/tasks.json` 为准，接口说明见 [编号迁移协议](numbering.md)。

范围为 Apartment H01–H10、Industry I01–I10、Office O01–O10、Retail R01–R10，共 40 任务，每任务 20 个固定初态，共 800 次试验的初态定义。五指手、夹爪、真机专项训练配方已收集，但不包含在这个 full40 场景套件中。

`resources/scenes/full40.tar.zst` 包含每任务的 `model.mjb`、`task.json`、20 份 `initial-XX.npz` 与 20 份 `initial-XX.json`。初态的小文件另在 `resources/scenes/full40/` 展开，便于查看。原始大小约 14.84 GB，逐文件 SHA-256 在 `manifests/scene-files.json`。压缩使用 zstd 长窗口，验证器已配置相应解码窗口。

初态保留 master seed、episode seed、case id、配置哈希、采样限制、model_* / data_* 状态数组；它们是冻结的空间随机化评测初态，不宣称与训练示范第 0 帧相同。原 `assets-manifest.json` 完整保留于 `sources/scenes/`。

原协议记录控制 50 Hz、物理步长 0.002 s、policy action 30 Hz、每任务 20 次、最大 9000 control steps。模型训练帧率与这个评测时序不是同一概念，不能互换。

## 依赖资产边界

| 资产 | 当前状态 | 检查方式 |
| --- | --- | --- |
| 40 个 MuJoCo 编译物理场景 | 已下载压缩包 | 全文件哈希、MuJoCo 3.3.1 加载 |
| 800 组初态和任务定义 | 已下载 | 哈希、model/data 状态数组（含 data_qpos/data_qvel）的维度与有限值 |
| 评分规则与 observer 源码 | 已下载快照 | 来源哈希、状态机测试；物理规则仍需轨迹回归 |
| 模拟器、SONIC、桥接相关源码 | `sources/simulation/` | 来源快照与排除项 |
| 原运行时可见资产清单 | `manifests/runtime-assets-observed.json` | 远端 regular 文件大小/哈希；不是完整依赖闭包 |
| Isaac 渲染资产、纹理、外部 MJCF 引用 | 未完成闭包打包 | 需解析引用并在无原路径环境验证渲染 |
| SONIC/其他控制器权重 | 未作为基础模型权重自动下载 | 需从控制器配置冻结确切模型与哈希 |
| 原始训练 Dataset.v3 | 本步骤不重复下载全量 | 需用现有数据发布流程锁定 split/episode/校验和 |

MJB 适合本次固定 MuJoCo 版本的物理加载验证，不代表可跨引擎版本兼容，也不替代可编辑场景源文件、资产授权说明与 Isaac 渲染资源。`external-path-audit.json` 列出源码中的原机器路径，后续应消除运行依赖，不能靠创建相同路径的软链接掩盖缺失。
