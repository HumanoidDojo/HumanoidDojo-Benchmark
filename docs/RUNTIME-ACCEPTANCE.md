# 最小训练与推理验收

本候选的运行范围是验证真实数据读取、实际参数更新、保存重载及合法动作输出。它不提供这些短训练权重，不代表正式训练质量、闭环任务成功或论文成绩。

Psi0、XR-1 保留已完成的短训练记录，并合入本轮三次推理复验。pi0.5、FastWAM、小米 Xiaomi-Robotics-1 和 GR00T 均已完成各 1 次更新、独立进程重载和 2 次推理；以 `resources/model-status.json` 和对应验收记录中的最终状态为准。StarVLA、OpenWAM 按所有者要求跳过运行验收，保留方法资料。

## 入口

安装主 CLI 后，以下命令仅转发到明确的模型适配器，不在 CLI 的 Python 环境中导入模型依赖：

```bash
humanoiddojo --repo /absolute/HumanoidDojo train pi05 -- --help
humanoiddojo --repo /absolute/HumanoidDojo infer pi05 -- --help
humanoiddojo --repo /absolute/HumanoidDojo train FastWAM -- --help
humanoiddojo --repo /absolute/HumanoidDojo infer GR00T -- --help
humanoiddojo --repo /absolute/HumanoidDojo infer Psi0 -- --help
```

Psi0、XR-1、pi0.5 使用各自 `portable/` 入口及显式镜像、数据、权重、tokenizer 等参数。pi0.5 的最小训练使用 `--steps 1`；XR-1 与 Psi0 保留历史 50 步诊断配方，本轮没有重复执行。Psi0 推理另需三枚已校验的派生依赖 wheel，见训练依赖构建说明。

FastWAM、小米、GR00T 使用 `portable/native/run.py`。它只提供本轮的一步训练诊断；正式预算和训练方法仍在各模型 policies 中。示例：

```bash
humanoiddojo --repo /absolute/HumanoidDojo train GR00T -- \
  --bindings /absolute/workspace/groot-bindings.json \
  --image sha256:REPLACE_WITH_VERIFIED_IMAGE_ID \
  --gpus 0 --output /absolute/workspace/groot-train
```

`--bindings` 为用户本地 JSON，不应包含凭据。所有路径必须为明确的绝对目录：

| 模型 | 必需绑定键 |
|---|---|
| 全部 native 模型 | `python`（对应 CPython 环境根目录）、`cuda`、`ffmpeg`、`data` |
| GR00T | `packages`（Python 3.12 的 site-packages）、`weights`（GR00T 权重目录）、`cosmos`（完整 Cosmos 固定快照） |
| FastWAM | `foundation`（Wan2.2-TI2V-5B）、`action_weights`（含指定 ActionDiT 文件的目录）、`text_cache`（对应任务提示的 T5 嵌入） |
| 小米 | `packages`、`packages_base`（Python 3.11 依赖）、`weights`（含 model_states_sonic80.pt）、`adam`（配套 FusedAdam 二进制）、`qwen`（Qwen3-VL-4B-Instruct 配置与 tokenizer） |
| 推理增加 | `checkpoint`（本次训练生成的权重目录） |

源码来自候选包的固定文件快照，运行前校验 SHA256。绑定的旧 Python 环境只读挂载，禁用用户 site 和 editable `.pth` 钩子；数据、基础权重、配置和 tokenizer 都只读。容器断网，输出必须在新目录。没有 NVIDIA Container Toolkit 时，可显式提供有清单和哈希的 `--driver-bundle`。

GR00T 和 FastWAM 的 H01 数据为 V4 50 Hz，小米为 V4 30 Hz；每项任务的全部 50 条 episode 用于训练统计。43 维关节输入由 46 维源向量依据 modality 语义选取和重排，不能直接截取前 43 维。模型动作填充、原始关节顺序和统计来源保存在转换收据中。

## 验收边界

本轮按所有者授权复用已有环境和资源，验证候选代码能在只读输入、断网容器中运行。它不是所有模型依赖的全新公开下载安装验收。模型原生代码、配置和 tokenizer 的获取说明与许可继续适用；本包不分发模型权重。

新建的诊断 checkpoint 只用于此次重载检查。任何正式训练或后续闭环评测均需显式配置预算、评测初态和完整控制资源。训练 loss 有限、权重发生更新和动作形状合法，均不能替代任务成功率。

## 最终入口与运行证据的对应

`validation/runtime/worker-identity.json` 核对最终 native 工作脚本与实际 GPU 推理时的脚本哈希。`validation/rc7-launcher-contracts.json` 记录可配置公开启动器的源码检查、断网/只读命令生成及边界测试；该启动器本轮不另重复所有 GPU 实验。`validation/rc7-installation.json` 记录最终源码组合的独立断网安装与 CLI 路由验收。三份场景校验在 `validation/scene-downloads/`；其中 full40 的历史下载通过与当前分发阻断是不同状态。
