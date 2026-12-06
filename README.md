# HumanoidDojo

`0.1.0rc7`：本地运行候选。提供任务定义、Dataset.v4 下载清单、模型训练方法、隔离运行入口和场景下载校验。新增 XR-1 H01/01 固定场景复现入口，见下文。

| 模块 | 范围 |
|---|---|
| 主任务 | 40 项任务、129 个阶段及编号映射 |
| 专项 | 保留五指手方法与资源清单；专项正式逐物理步评分证据仍不齐全 |
| 训练数据 | 固定 V4 版本；每任务全部 50 条示范训练，评测使用另行定义的仿真初态 |
| 模型 | 8 个模型的方法资料；6 个已有最小训练/推理通过记录；StarVLA、OpenWAM 跳过运行验收 |
| 训练与推理 | 显式输入、断网容器、只读资源、新输出目录；逐模型状态见 `resources/model-status.json` |
| 场景 | 新增741 H01/01复现包；历史三个包保留授权下载校验记录，旧full40仍禁用默认下载 |
| 评分与闭环 | 方法资料保留；本候选不声称完成整套公开闭环安装与运行验收 |

## XR-1 抱箱复现（H01/01）

[741 场景复现指南](portable/xr1_h01/README.md)提供场景下载、正式 checkpoint-40000 接入与校验、Isaac Sim PathTracing 渲染、冻结初态和种子的运行入口。下载清单固定 Hugging Face commit、文件大小和 SHA256；Dockerfile 固定已验证的 Python 依赖。运行一轮后自动停止模型和渲染进程。

这是一个已成功的 H01/01 样例，不代表所有任务或随机初态的成功率。场景存于现有私有 Hugging Face 仓库，使用者需获得读取权限；SONIC控制器按固定版本从该私有资源版本下载，并保留NVIDIA上游来源，XR-1正式权重由使用者取得。GitHub 保存代码、配置、安装和验证入口。

## 安装主 CLI

主 CLI 使用 Python 3.10+，无机器学习依赖。代码与 workspace 分开：

```bash
python3 -m venv /absolute/workspace/cli-env
/absolute/workspace/cli-env/bin/python -I -m pip install --no-index --no-deps /absolute/HumanoidDojo/dist/humanoiddojo-0.1.0rc7-py3-none-any.whl
/absolute/workspace/cli-env/bin/python -I -B -m humanoiddojo.cli --repo /absolute/HumanoidDojo doctor
/absolute/workspace/cli-env/bin/python -I -B -m humanoiddojo.cli --repo /absolute/HumanoidDojo check
```

请将示例绝对路径替换为实际路径。安装 CLI 不安装 CUDA、模型环境或模型权重。

## 数据、场景与模型入口

```bash
humanoiddojo --repo /absolute/HumanoidDojo data --help
humanoiddojo --repo /absolute/HumanoidDojo scenes list
humanoiddojo --repo /absolute/HumanoidDojo scenes download \
  --bundle fivefinger-render-control --output /absolute/workspace/scenes \
  --token-file /absolute/private/hf-read-token
humanoiddojo --repo /absolute/HumanoidDojo models
humanoiddojo --repo /absolute/HumanoidDojo train pi05 -- --help
humanoiddojo --repo /absolute/HumanoidDojo infer GR00T -- --help
```

场景仓库在验收时为私有仓库，下载需要所有者授权的读取凭据；不要提交凭据文件。下载通过大小及 SHA256 验证后才落为正式文件，不自动解包或执行包中代码。基础权重由使用者按各模型说明获取，本候选不包含基础或训练后权重。

[最小训练与推理验收](docs/RUNTIME-ACCEPTANCE.md) · [训练准备](docs/TRAINING-PREPARATION.md) · [当前范围](docs/CURRENT-SCOPE.md) · [手动发布待办](docs/MANUAL-PUBLICATION.md)

## 公开发布前

运行检查通过不等于所有第三方资产均获再分发授权。办公椅分发落实及其余许可收尾按所有者要求暂缓，完整场景尚不能据此公开。石灰石地面历史 CC0 依据已补强，保留文件对应限度，见第三方说明及发布状态。数据采集初态的剩余历史追查按所有者要求暂缓。所有验证只记录实际通过范围，不把最小训练当作正式 benchmark 成绩。

第三方组件保留各自许可，见 [THIRD_PARTY.md](THIRD_PARTY.md)。旧 full40 下载仍保持禁用；新增 H01 复现包不改变其许可状态。
