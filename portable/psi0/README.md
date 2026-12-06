> rc6 当前说明：训练依赖已切换为独立派生锁；旧 GPU 验收不能自动沿用。公开源码/依赖准备入口见 `docs/TRAINING-PREPARATION.md`，train 仍未启用。下文历史记录保留原范围。

> rc5 当前更新：Psi0 CPU 转换已通过本轮真实样本验证。下文是旧候选资料；训练/评分/闭环仍不可据此声称本候选可运行。当前操作以根 README 和 docs/PSI0-QUICKSTART.md 为准。

> rc4 归档资料：下文保留父候选的操作与验收描述，不表示本方法目录具备相同运行能力。请先阅读[当前范围](../../docs/CURRENT-SCOPE.md)；以根 README 的入口说明为准。

# Psi0 独立转换与训练入口（候选）

本模块为 Dataset.v4 的 Humanoid-Main / 30hz 数据建立独立的 Psi0 输入视图，复用仓库内冻结的模型和训练源码。原始数据始终只读；所有派生数据、统计量、缓存与训练结果写入另一个目录。原 `benchmark/` 封存内容未修改。

2026-12-06 候选已整合显式 50 步诊断导出、独立重载和闭环入口。历史真实 GPU 与 H01 闭环证据见 [M3 样板进度与使用方法](M3.md)；本轮整合的下载/转换验证独立记录，不冒充重新训练。

首次使用建议从 [固定 V4 真实样本下载与转换](../../docs/PSI0-QUICKSTART.md) 开始。该流程不需要基础权重或 GPU。

验收目标是 Dataset.v4 的转换、训练与评分链路；V3 仅作为归档代码和配方的历史来源，不要求复现 V3 数据或成绩。

已有 H01 真实 episode（702 帧）的转换、9 项转换与异常输入测试，以及基础权重加载和8卡50步短训练记录，见 GPU 验收报告（父候选引用未随本包提供：`validation/gpu/README.md`）。后续 H01 闭环与真实轨迹复算见 [M3](M3.md)。这些执行证据不代表任务成功、当前 V4 正式成绩或其他7个模型通过。

## 安装与环境隔离

宿主机只需要 Linux x86_64、系统 Python 3 和 Docker。先拉取完整仓库及 Git LFS 对象，并获取仓库锁定的 CPU 镜像：

```bash
git lfs pull
docker pull "$(cat benchmark/runtime/image.txt)"
```

以下命令从仓库根目录执行。入口使用 Python `-I -B`，不读取宿主机 Python 包和用户 site-packages。转换在固定 digest 的 Python 3.12 容器内运行，依赖从仓库 wheel 离线安装至容器临时目录，版本及 SHA256 见 `requirements.lock` 和 `wheels-manifest.json`。不会安装到本机 Conda/venv。

容器禁止联网，根文件系统、仓库、数据和权重挂载均只读；只开放显式输出目录和容器临时空间写入。不会挂载本机 HOME、SSH 或 Hugging Face 缓存。CPU 命令不申请 GPU。代码会检查挂载属性，并校验 `source-lock.json` 中冻结的源码文件。

## 从真实数据建立独立视图

下面路径是示例，请替换为已经下载到该机器上的资源路径；变量必须加引号。`--data` 指向一个任务的 `30hz` 目录，不是 Dataset.v4 根目录。实际 `Humanoid-Main ` 目录名可能含结尾空格，应保留该名字，不要重命名源目录。

```bash
SOURCE='/srv/downloads/Dataset.v4/Humanoid-Main /Apartment/H01/30hz'
OUTPUT='/srv/dojo-derived/psi0-h01-episode0'
/usr/bin/python3 -I -B portable/psi0/run.py convert \
  --data "$SOURCE" --output "$OUTPUT" \
  --task-id H01 --numbering-version user-reordered-20261128-v2 \
  --episodes 0
```

结果位于 `$OUTPUT/view`。不得把输出放入源数据目录、其父级 Dataset.v* 目录、仓库或权重目录中。已存在的 `view` 不会覆盖。视频以独立文件原样复制；不建立依赖原目录的软链接或硬链接。读取的源文件会在转换前后重新计算 SHA256。即使转换失败，也只清理本次创建的临时输出，不修改输入。

`--episodes` 显式选取源 episode 编号；省略时尝试选择该任务的全部 episode。任何选择包含源数据标为训练范围以外的 episode 都会拒绝。输入的任务提示词必须与当前公开任务表中的指定 ID 精确匹配；不自动改写提示词或推断历史编号。当前支持 Main / 30 Hz / LeRobot v2.1；不自动重采样 50 Hz，不适用于 Dex、Tac、Real。

## 数据与配方约定

| 字段 | 原始 Dataset.v4 | 独立 Psi0 视图 | 模型输入 |
| --- | --- | --- | --- |
| 状态 | 46 维 | 43 维，按关节名称重排，视图中排除重力 3 维 | padding 至 45 维 |
| 动作 | 78 维 | 保留 motion token 64 维和手部目标 14 维，手部按名称重排 | padding 至 80 维 |
| 视频 | `observation.images.ego_view` | 字节不变，键名改为 `observation.images.egocentric` | 使用冻结配方的变换 |
| episode | 源编号 | 连续编号，并另存来源映射 | 30 帧动作窗口 |

这里的“排除”和“重排”仅作用于新视图，原 Parquet、视频、元信息和统计量均不写入。维度、关节顺序和动作语义由 `contract.json` 定义；缺列、未知关节、时间戳/视频不一致会报错。

Dataset.v4 的 canonical `action` 使用手部 teleop 目标；旧 V3 配方转换器使用 `action.wbc` 手部目标，两者语义不同。本入口不把 V4 冒充 V3 训练复现，也未验证二者训练效果或评分相同。归一化统计量仅来自本次选中的训练帧，不使用源目录的全量统计量。小样本转换不等于冻结了正式全量数据划分。

训练桥接保留归档 Psi0 配方的主要参数：seed 292285、8 个进程、每卡 batch 16、全局 batch 128、学习率 1e-4、动作窗口 30、训练 action header、正式 40000 steps。`--steps 50` 用于短训练验证，不代表收敛结果。当前沿用归档脚本的同一训练/验证视图，尚无独立 held-out 验证结论。

## 权重预检与后续训练

必须显式提供已经下载的基础权重与 CLIP 目录，不自动下载、不回退到服务器路径。基础目录需要 `config.json`、`model.safetensors`、`action_header.safetensors`、`tokenizer_config.json`、`tokenizer.json`、`vocab.json`、`merges.txt`、`preprocessor_config.json`、`video_preprocessor_config.json`。CLIP 目录需要 `config.json`、`model.safetensors`、`tokenizer_config.json`、`vocab.json`、`merges.txt`。

```bash
FOUNDATION='/srv/downloads/psi0-foundation'
CLIP='/srv/downloads/clip-vit-large-patch14'
/usr/bin/python3 -I -B portable/psi0/run.py plan \
  --data "$OUTPUT/view" --weights "$FOUNDATION" --clip "$CLIP" \
  --output /srv/dojo-derived/psi0-plan
```

`plan` 仅验证视图、参数、文件完整性与权重头部结构，不导入 GPU 模型配置，也不验证全部权重内容。已补齐 [固定版本下载清单、独立下载及全文件验证工具](weights/README.md)，20 个文件共约 12.95 GB，现有权重已在断网只读容器中通过全部 SHA256 校验。基础权重是 Psi0 微调依赖，单独使用任务、场景或评分器不需要下载；本模块不包含权重。权重再分发许可仍待正式发布审查。

GPU 镜像的下载、离线构建和验证步骤见 [独立 GPU 环境](gpu/README.md)。`validate-config`、`validate-data` 和 `train` 必须显式提供 `--image 名称@sha256:...` 或本机构建的 `sha256:镜像ID`。按以下顺序运行：

```bash
# GPU_IMAGE 设置为本机构建回执中的不可变 image_id。
/usr/bin/python3 -I -B portable/psi0/run.py validate-config \
  --data "$OUTPUT/view" --weights "$FOUNDATION" --clip "$CLIP" \
  --image "$GPU_IMAGE" --output /srv/dojo-derived/psi0-config
/usr/bin/python3 -I -B portable/psi0/run.py validate-data \
  --data "$OUTPUT/view" --weights "$FOUNDATION" --clip "$CLIP" \
  --image "$GPU_IMAGE" --output /srv/dojo-derived/psi0-data-check
/usr/bin/python3 -I -B portable/psi0/run.py train \
  --data "$OUTPUT/view" --weights "$FOUNDATION" --clip "$CLIP" \
  --image "$GPU_IMAGE" --steps 50 --memory 128g --output /srv/dojo-derived/psi0-short-train
```

实际训练要求 8 张可用 GPU、输出目录至少 20 GiB 空闲空间。入口不隐式改为单卡，不隐式恢复已有 run。训练缓存和 checkpoint 仅写入独立输出目录。

## 验证与版本

```bash
/usr/bin/python3 -I -B portable/psi0/run.py test \
  --output /srv/dojo-derived/psi0-contract-tests
```

结果写入 `run-status.json` 及对应模式报告。`validation/acceptance.json` 汇总 CPU 与 GPU 验收；原 CPU 阶段回执及当时代码哈希保留于 `validation/cpu-stage1-acceptance.json`，当前代码的测试和 GPU 运行证据位于 `validation/gpu/`。CPU `plan` 的集成检查使用专门的合成权重结构夹具，不能视为真实权重加载；真实权重的只读结构检查另列于报告中。

`source-lock.json` 固定复用源码，`contract.json` 固定数据协议；每个转换结果记录转换器、协议、源文件及派生文件哈希。原封存包与本次整合状态分别保留。候选整合不自动上传、发布或重跑历史GPU/评分验证。
