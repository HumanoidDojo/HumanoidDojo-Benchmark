> rc4 归档资料：下文保留父候选的操作与验收描述，不表示本方法目录具备相同运行能力。请先阅读[当前范围](../docs/CURRENT-SCOPE.md)；以根 README 的入口说明为准。

# HumanoidDojo · GuoBench 交付候选

本版按照指定图鉴冻结公开编号：`user-reordered-20261128-v2`。40 项任务中 25 项改号，129 个阶段完成对应；当前评分逻辑仍为 `phase-completion-v1-20261203`。本版由原封存包派生，原包未改动；此公开导出由所有者授权上传；尚未创建正式 Release。

**公开入口：[任务展示页](public/index.html) · [40 项编号对照](public/TASKS.md) · [冻结映射表](manifests/task-numbering.json)。**

公开 `R01` 是扫码任务，调用的原运行任务为 `R08`。所有 API 输入必须明确 `numbering_version`，禁止猜测旧编号。场景几何、800 初态、seed、原始数据身份、模型权重和训练参数不会随编号更改。原评分器、阈值与物体名字也保持原样。

## 运行

在本 README 所在目录执行。Docker 镜像在 `runtime/image.txt` 按 digest 固定；新机器先获取该镜像，运行时不联网。

```bash
docker pull "$(cat runtime/image.txt)"
./isolated.sh verify
./isolated.sh verify-numbering
./isolated.sh verify-scenes
```

所有入口均使用离线容器、只读包目录和独立可写输出目录，不使用宿主 Python、Conda、模型缓存或原服务器路径。`verify-numbering` 验证 40 任务/129 阶段映射、800 初态身份、240 个合成评分对照、120 个数据元信息对照和错误输入拒绝。

## 数据、场景、评分接口

```bash
mkdir -p ../demo-data ../demo-scene ../demo-score
cp examples/dataset.input.jsonl ../demo-data/
cp examples/scene-request.json ../demo-scene/
cp examples/observations.jsonl ../demo-score/
./isolated.sh data ../demo-data
./isolated.sh scene ../demo-scene
./isolated.sh score ../demo-score
```

数据和观测样例是合成的接口测试，不能用作实测成绩或训练示范。场景入口解析真实已冻结资源；示例默认只解析索引。设 `materialize: true` 可将选中任务的场景/初态展开到新的独立输出目录。

| 交付内容 | 位置 |
| --- | --- |
| API 协议与迁移边界 | [编号迁移说明](docs/numbering.md) |
| 公开任务/阶段、名称、难度、场景 | [任务注册表](public/tasks.json) |
| 新编号绑定的模型、初态、哈希、seed | [场景索引](public/scenes.json) |
| 真实历史 Dataset.v3 审计对应关系 | [数据任务目录](public/data-catalog.json) |
| 公开模型训练分组对应关系 | [训练配方索引](public/recipes/) |
| 源码/配方/安装/权重依据 | [训练说明](docs/training.md)、[安装](docs/installation.md)、[权重](docs/weights.md) |
| 当前评分定义及运行结果格式 | [评分说明](docs/scoring.md) |
| 历史名称/规则文本差异 | [差异记录](public/label-rule-differences.json) |
| 安装、数据、评分和场景验收 | `../validation/` |

`public/` 是本版公开元信息的入口；`sources/`、`recipes/` 和 `evidence/` 保留原运行编号和来源快照，不应作为新编号界面直接展示。图片为 2026-11-28 历史初态示意，不代表新策略执行结果或当前资产逐像素一致。旧图鉴的质量加权和重抓扣分计算器未启用。

本版没有新增完整训练数据，也没有重训模型。GPU 安装/短训、完整 Isaac 渲染与控制器资源闭包、真实策略闭环评测仍未验收。公开导出已去除本地安装回执、在线调度记录和实际服务器地址，保留上游许可。历史源码中的绝对路径仍是待移植的来源信息，不应直接当作本机运行入口；第三方代码和资产不自动适用根目录 MIT 许可。详见 [剩余工作](docs/release-readiness.md)。
