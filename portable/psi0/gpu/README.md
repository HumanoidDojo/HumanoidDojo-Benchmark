> rc6 当前说明：训练依赖已切换为独立派生锁；旧 GPU 验收不能自动沿用。公开源码/依赖准备入口见 `docs/TRAINING-PREPARATION.md`，train 仍未启用。下文历史记录保留原范围。

> rc4 归档资料：下文保留父候选的操作与验收描述，不表示本方法目录具备相同运行能力。请先阅读[当前范围](../../../docs/CURRENT-SCOPE.md)；以根 README 的入口说明为准。

# Psi0 独立 GPU 环境

此目录用于 Dataset.v4 的 Psi0 安装与短训练验证。环境从固定的 Python 3.11.14 基础镜像和下载的 wheel 构建，不复制旧虚拟环境，不把基础权重或训练数据打入镜像。训练源码始终从当前仓库的只读挂载导入。

## 构建流程

2026-12-04 已通过离线构建、实际配置导入、真实数据预处理、8 张 A800 CUDA 运算和 50 步短训练验证，详见 验收报告（父候选引用未随本包提供：`../validation/gpu/README.md`）。镜像 ID 为 `sha256:e58293f55579039b4890182774bcdccf8a5797df3438a2a4b69e2fb75d17f459`，大小 12,777,999,793 字节；该 ID 属于本次本机构建，未发布到远端镜像仓库。重新构建应使用自己的回执 ID。

核心版本来自归档配方的依赖记录：PyTorch 2.7.0、torchvision 0.22.0、transformers 4.57.1、FlashAttention 2.7.4.post1。LeRobot 固定到 `songlin/lerobot` 的提交 `09929d8057b044b53aecaf5c6d7eb71f99e8beb9`。`requirements.in` 和 `observed-constraints.txt` 是解析输入，不能代替最终安装锁。

`requirements.lock` 和 `wheels-manifest.json` 已冻结 138 个 wheel（3,821,717,348 字节），记录确切版本、文件大小和 SHA256；`wheel-origins.json` 记录下载来源。上游特定源码归档与 FlashAttention 的下载校验值见 `source-downloads.json`。3 个源码构建的 wheel 随仓库保留，避免要求使用者重新编译出相同字节。

FlashAttention 上游文件名含 CUDA/PyTorch 构建后缀，但内部元信息的版本为 `2.7.4.post1`。下载器以匹配内部元信息的规范 wheel 文件名保存，二进制字节与上游 SHA256 保持不变；构建变体仍由原始下载 URL 和 `source-downloads.json` 明确记录。

从仓库根目录执行：

```bash
docker pull "$(cat portable/psi0/gpu/base-image.txt)"
/usr/bin/python3 -I -B portable/psi0/gpu/fetch_wheels.py \
  --output /srv/dojo-build/psi0-wheels
/usr/bin/python3 -I -B portable/psi0/gpu/build_image.py \
  --bundle /srv/dojo-build/psi0-wheels \
  --receipt /srv/dojo-build/psi0-image.json
```

下载目录必须全新，且位于仓库及 Dataset.v* 之外。下载阶段只写独立构建目录，不安装宿主机包。构建阶段逐个核对 wheel，并以 `--network none`、`--require-hashes` 和 `--no-index` 安装，执行 `pip check`。安装过程中不联网补依赖。

镜像回执中的 `image_id` 是不可变的 `sha256:...`，可直接传给 `run.py --image`；也可以使用已拉取的 `名称@sha256:...`。浮动标签不能用于验证与训练。镜像未自动发布到任何镜像仓库。

## 验证顺序

将 `VIEW`、`FOUNDATION`、`CLIP` 设置为该机器上实际下载或准备好的目录；`GPU_IMAGE` 取构建回执中的 image_id。不要把这些路径设为旧虚拟环境。

```bash
/usr/bin/python3 -I -B portable/psi0/run.py validate-config \
  --data "$VIEW" --weights "$FOUNDATION" --clip "$CLIP" \
  --image "$GPU_IMAGE" --output /srv/dojo-runs/psi0-config
/usr/bin/python3 -I -B portable/psi0/run.py validate-data \
  --data "$VIEW" --weights "$FOUNDATION" --clip "$CLIP" \
  --image "$GPU_IMAGE" --output /srv/dojo-runs/psi0-data
/usr/bin/python3 -I -B portable/psi0/run.py train \
  --data "$VIEW" --weights "$FOUNDATION" --clip "$CLIP" \
  --image "$GPU_IMAGE" --steps 50 --memory 128g --output /srv/dojo-runs/psi0-train
```

前两项不申请 GPU，不加载完整策略执行训练。`validate-config` 导入实际配置并检查依赖来源；`validate-data` 用真实 LeRobot 加载器抽查首帧、中间帧、末帧，完成视频解码、归一化、状态/动作 padding 及 VLM 图像和文本预处理。

短训练保留 8 卡、每卡 batch 16、全局 batch 128 和冻结 VLM/训练 action header 的设置。启动前要求 GPU 0–7 没有已有计算进程，不停止其他作业；不隐式降为单卡。50 步用于验证训练链路，不是正式成绩，不保存正式 40000 步 checkpoint。

单机分布式通信固定为 `127.0.0.1:29500`，NCCL/Gloo 使用 `lo`，无需容器外网络或主机名解析。运行时断网，仓库、数据、权重和容器根目录均只读。缓存、W&B 离线记录和结果只写临时空间或指定输出目录。`execution.json` 记录镜像标识、代码哈希、挂载属性和网络接口；`environment.json` 记录实际模块位置与依赖版本；`run-status.json` 是该次执行成功与否的最终状态。

宿主 NVIDIA 驱动与 GPU 设备是必要的运行条件，需单独记录版本；它们不属于 Python 依赖包。这里不会安装或修改宿主驱动、Docker daemon 或原有 Conda/venv。

本次验证宿主条件：8 × NVIDIA A800-SXM4-80GB、NVIDIA 驱动 550.127.05、Docker 24.0.9、Linux x86_64；训练容器使用 128 GiB 内存上限和 8 GiB 共享内存。需具备可运行 `docker run --gpus` 的 NVIDIA 容器运行环境。其他硬件/驱动组合尚未验证。固定种子不保证浮点运算逐位一致；本次注意力反向计算提示使用非确定性内核。

### 未配置 NVIDIA Container Toolkit 的主机

另提供显式驱动快照方式；它不安装主机 Python 包，也不修改 Docker 守护进程配置。仅 NVIDIA 硬件设备和匹配当前内核驱动的用户态驱动库进入容器；Python、PyTorch、CUDA 计算库及模型依赖仍来自固定镜像。

```bash
python3 -I -B portable/psi0/gpu/snapshot_driver.py \
  --library-directory /usr/lib/x86_64-linux-gnu \
  --nvidia-smi /usr/bin/nvidia-smi \
  --output "$NEW_DRIVER_BUNDLE"
```

目录与程序路径须明确指向当前主机的驱动安装位置。工具拒绝覆盖已有目录，仅复制文件名匹配当前驱动版本的库，并保存逐文件 SHA256。该清单含本机来源路径，属于安装溯源记录，不应直接作为公开元信息。

训练或 `run_inference.py` 命令增加 `--driver-bundle "$NEW_DRIVER_BUNDLE"`。启动器检查驱动版本、文件清单和完整哈希，将快照只读挂载到 `/dojo-driver`，仅暴露所选 GPU 及必要的控制设备。默认不传此参数时仍使用 NVIDIA Container Toolkit。该替代方式已通过 550.127.05 驱动、8 张 A800 的实际 CUDA 运算与 50 步训练验证；不代表支持 Isaac RTX 渲染或所有驱动版本。
