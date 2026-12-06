> rc4 归档资料：下文保留父候选的操作与验收描述，不表示本方法目录具备相同运行能力。请先阅读[当前范围](../../docs/CURRENT-SCOPE.md)；以根 README 的入口说明为准。

# XR-1 独立训练入口（Dataset.v4）

此入口提供训练方法；不随仓库分发基础权重、优化器状态或训练产出。当前实现范围为 H01、50 Hz、全部 50 条训练 episode。其他任务、五指手和闭环评测不自动获得本入口的验收结论。

## 输入与隔离

- 使用固定 V4 revision 下载后的 H01/50Hz 原生目录，绑定 `binding/data.json` 中每个文件的大小和 SHA256。不得以服务器旧数据目录替代。
- XR-1 直接读取原生 Parquet、视频及 modality 定义：46 维状态（含重力方向）、78 维动作（64+7+7）、50 帧动作块。
- `convert` 是只读数据视图转换，输出字段定义、50 条 episode 的读取/视频抽查和训练集归一化统计，不重复编码视频，不写入原数据。
- 所有模型导入只发生在指定 SHA256 镜像内。源码、数据、绑定表、基础资源均只读挂载；根文件系统只读；容器断网；输出目录必须全新且与输入分离。宿主 Python/Conda、HOME 和 HF 缓存不挂载。
- 无 NVIDIA Container Toolkit 的机器可以显式指定经过 SHA256 与驱动版本校验的 `--driver-bundle`，只引入设备节点和驱动动态库。

## 源码与配方

原始源码仍位于 `benchmark/sources/models/XR-1`，逐文件身份由 `policies/XR1/source-files.json` 固定。`prepare.py` 校验后生成独立 overlay，先补入按原始 `source_provenance.json` 哈希核验的 20 个上游 datasets 源码文件，再修改 tokenizer 配置及其显式本地加载入口。旧归档曾将这个代码目录排除；补充源码与身份记录单独保存在 `source-supplement/` 和 `source-supplement.json`。归档源码不变，缺资源报错，不搜索旧路径。

`recipes.json` 区分 50 步诊断配方和 40000 步 V4 H01 训练配方。诊断使用 8 GPU、每卡 batch 1、全局 batch 8；40000 步入口使用梯度累积 4、全局 batch 32。两者都使用全参数训练、bf16、AdamW 和 ZeRO-2。后者未执行完整训练，不能声称复现了历史 V3 论文结果。历史多场景配方另见 `policies/XR1/recipe-index.json`。

新容器使用 Python 3.11、PyTorch 2.7、Transformers 4.49。历史清单中 positional-encodings 6.0.4 要求 Python >=3.12，因此本入口显式选择 6.0.3；属于新的便携环境，不能把历史环境盘点当成安装锁。最终安装报告、固定镜像与验收状态以同目录验证材料为准。

## 构建模型环境

基础镜像固定为 `sha256:e58293f55579039b4890182774bcdccf8a5797df3438a2a4b69e2fb75d17f459`，来自先前通过验收的独立 Python/CUDA 安装镜像（重建材料见 `../psi0/gpu/`），不含模型权重或宿主环境。新增依赖由 `environment-files.json` 固定文件大小、PyPI SHA256 与来源；两份 lock 固定安装版本和哈希。

在仓库外建立构建目录，复制本目录 Dockerfile、两份 lock、environment-files.json、system-files.json、verify_artifacts.py、patch_deepspeed.py 和 .dockerignore；使用 `fetch_environment.py --manifest <manifest> --output <build>/wheelhouse` 下载（可选 `--mirror` 仅改变传输地址，仍校验原始 PyPI 哈希）。再以 `fetch_environment.py --manifest <system-files.json> --output <build>/system-packages` 下载固定 FFmpeg 系统依赖。执行 `docker build --network none --iidfile <build>/image.id <build>`。DeepSpeed 0.17.6 的可选算子探测增加一个带源码哈希校验的补丁：缺少 CUDA 编译器时把对应可选算子标记为不可用，不再让整个库导入失败。此配方只验证传入的 PyTorch AdamW 与 ZeRO-2，不声明支持那些可选编译算子；补丁记录保存在镜像 `/xr1-build/deepspeed-patch.json`。全部安装与 DeepSpeed 构建离线进行；`pip check` 必须通过。需先取得指定基础镜像，不能用任意本机镜像替代。完整镜像公开托管仍是发布交付项，未因本机存在而视为公开可下载。


### 在独立工作区构建（无需取得作者本机镜像）

先按 Psi0 环境文档生成镜像和 `psi0-image.json`。该回执的 image_id 来自你自己的固定材料构建，不要求它与作者本机构建的 ID 相同。以下 `REPO` 和 `WORK` 为你显式指定的绝对路径；`WORK/xr1-build` 必须不存在。

```bash
mkdir "$WORK/xr1-build"
for file in Dockerfile requirements.lock deepspeed.lock environment-files.json system-files.json verify_artifacts.py patch_deepspeed.py .dockerignore; do
  cp "$REPO/portable/xr1/$file" "$WORK/xr1-build/$file"
done
/usr/bin/python3 -I -B "$REPO/portable/xr1/fetch_environment.py" --manifest "$WORK/xr1-build/environment-files.json" --output "$WORK/xr1-build/wheelhouse"
/usr/bin/python3 -I -B "$REPO/portable/xr1/fetch_environment.py" --manifest "$WORK/xr1-build/system-files.json" --output "$WORK/xr1-build/system-packages"
PSI0_IMAGE=$(/usr/bin/python3 -I -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["image_id"])' "$WORK/psi0-image.json")
docker --context default build --network none --pull=false --build-arg BASE_IMAGE="$PSI0_IMAGE" --iidfile "$WORK/xr1-build/image.id" "$WORK/xr1-build"
IMAGE=$(cat "$WORK/xr1-build/image.id")
```

`--build-arg BASE_IMAGE` 必须使用上述固定材料构建回执中的身份，不能省略后改用任意浮动标签。不要把这个私有构建目录或权重一起上传。构建通过不自动代表训练成功，后续按本文入口验证。

## 获取外部基础资源

Stage3 从上游 Stage2 初始化，需要该基础模型及 PaliGemma tokenizer/config；不需要另下一份 PaliGemma 基础权重或 Stage1 权重。资源只下载到独立工作区，按固定版本/大小/SHA256 校验。遵守对应上游许可与访问条件。

```bash
python3 -I -B "$REPO/portable/xr1/fetch_inputs.py" --repo "$REPO" --bundle stage2 --output "$WORK/stage2" --receipt "$WORK/binding/weights.json"
python3 -I -B "$REPO/portable/xr1/fetch_inputs.py" --repo "$REPO" --bundle tokenizer --output "$WORK/tokenizer" --receipt "$WORK/binding/tokenizer.json"
```

`data.json` 必须来自已经校验通过的固定 V4 下载，不是从未经校验的任意本地目录生成。验收样例绑定见本目录的数据绑定清单（仅文件身份，不含数据载荷）。

## 使用

`REPO`、`WORK`、`DATA` 均为用户显式指定的绝对路径；`IMAGE` 为验收镜像完整 SHA256。每个输出目录必须不存在。`binding` 中包含 data.json、weights.json、tokenizer.json。H01 数据下载并校验后，将本目录 `h01-v4-files.json` 原样复制为工作区的 `binding/data.json`；入口还会再次检查所有 106 个文件。

```bash
# 先用单卡检查运行时，不代表模型训练或 benchmark 成绩。
python3 -I -B "$REPO/portable/xr1/run.py" probe --repo "$REPO" --image "$IMAGE" --output "$WORK/gpu-probe"
python3 -I -B "$REPO/portable/xr1/run.py" convert --repo "$REPO" --image "$IMAGE" --data "$DATA" --binding "$WORK/binding" --output "$WORK/converted"
python3 -I -B "$REPO/portable/xr1/run.py" validate --repo "$REPO" --image "$IMAGE" --data "$DATA" --binding "$WORK/binding" --weights "$WORK/stage2" --tokenizer "$WORK/tokenizer" --output "$WORK/validated"
python3 -I -B "$REPO/portable/xr1/run.py" train --steps 50 --repo "$REPO" --image "$IMAGE" --data "$DATA" --binding "$WORK/binding" --weights "$WORK/stage2" --tokenizer "$WORK/tokenizer" --output "$WORK/trained"
python3 -I -B "$REPO/portable/xr1/run.py" reload --repo "$REPO" --image "$IMAGE" --data "$DATA" --binding "$WORK/binding" --weights "$WORK/stage2" --tokenizer "$WORK/tokenizer" --checkpoint "$WORK/trained/run/checkpoint-50" --output "$WORK/reloaded"
```

统一 CLI 对应 `convert --model xr1`、`train --model xr1`、`infer --model xr1`。XR-1 的 `eval` / `score` 不会回退调用 Psi0；当前明确拒绝。

保存项包括有效训练配置、数据字段与统计、源码 overlay、依赖版本、隔离记录、模型/优化器/调度器/RNG 状态及模型文件校验。独立重载校验数据、基础资源、tokenizer、源码与镜像身份，严格加载模型，并以 3 条真实观测检查 50×78 动作块及反归一化结果。只检查训练与推理工程通路，不代表任务成功或正式 benchmark 成绩。当前没有开放隐式续训入口。

## 验证边界

请查看 `validation.json`（生成后）与主仓库模型支持矩阵。容器安装、数据读取、训练、重载分别记录；任何未通过项都不能因入口存在而标为通过。
