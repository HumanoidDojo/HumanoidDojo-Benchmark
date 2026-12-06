> rc4 归档资料：下文保留父候选的操作与验收描述，不表示本方法目录具备相同运行能力。请先阅读[当前范围](../../docs/CURRENT-SCOPE.md)；以根 README 的入口说明为准。

# 安装方式与环境版本

本版公开编号已迁移到 `user-reordered-20261128-v2`。下文来源路径、原始配方和规则证据仍保留运行编号；公开任务以 `public/tasks.json` 为准，接口说明见 [编号迁移协议](numbering.md)。

## 当前可运行的评分/场景检查环境

运行 `./isolated.sh verify`。基础镜像由 `runtime/image.txt` 固定；16 个 wheel 在 `runtime/wheels/`，每个版本和 SHA-256 在 `runtime/requirements.lock`。安装使用离线 `pip --require-hashes --no-index`，随后导入检查，不修改宿主环境。

## 模型环境观察与安装依据

下表来自原解释器可见的 dist-info。XR-1/GR00T 和小米存在多个 site-packages，元数据顺序不等同于所有模块实际 import 版本；重复版本详见 `model-environments.json`。因此这里只能作为重建依据，不能声称已经生成可复现 GPU 锁文件。

| 模型 | Python | Torch | Transformers | DeepSpeed | 模型安装源 |
| --- | --- | --- | --- | --- | --- |
| Psi0 | 3.11.15 | 2.7.0 | 4.57.1 | 0.17.1 | `sources/models/Psi0` |
| XR1 | 3.12.1 | 2.9.0+cu128 | 4.49.0 | 0.17.6 | `sources/models/XR-1/source` |
| pi05 | 3.11.18 | 2.7.1 | 4.53.2 | — | `sources/models/pi05/external/openpi` |
| GR00T | 3.12.1 | 2.9.0+cu128 | 4.49.0 | 0.17.6 | `sources/models/Isaac-GR00T` |
| FastWAM | 3.11.18 | 2.7.1+cu128 | 4.49.0 | 0.18.5 | `sources/models/FastWAM` |
| StarVLA | 3.11.18 | 2.6.0 | 4.57.0 | 0.16.9 | `sources/models/starvla/source` |
| OpenWAM | 3.10.12 | 2.8.0 | 5.20.2 | — | `sources/models/OpenWAM` |
| XiaomiXR1 | 3.11.18 | 2.8.0+cu128 | 4.57.1 | 0.18.9 | `sources/models/Xiaomi-Robotics-1/sonic` |

每个模型应使用独立 GPU 容器；不要把全部模型 pip 安装进同一环境，也不要复制旧 `.venv`。已归档 `pyproject.toml` / requirements / 依赖观察记录，来源版本在 `manifests/source-versions.json`。Git 不存在时使用本次源码快照哈希，不能伪造 commit。

## 各模型安装方法

- **Psi0**：以 `Psi0/pyproject.toml` 和 README 的训练依赖为基础。包含嵌套 VILA/GR00T 等源码，检查 `provenance` 排除项后补齐所选训练路径依赖；仅安装顶层包不足以证明可训练。
- **XR-1**：以 `XR-1/source/pyproject.toml` 构建；整理原 overlay 和原环境继承的依赖，先解决重复 Transformers 元数据。使用本次源码快照，不直接拉取浮动 main。
- **pi05**：安装归档的 `pi05/external/openpi` 及其 openpi-client；保留 `uv.lock` 和 LeRobot 来源。JAX 0.5.3 单独验证 GPU wheel/驱动组合，源码已记录本地改动。
- **GR00T**：安装 `Isaac-GR00T/pyproject.toml`；`GR00T-N1.7-3B` 是权重/配置包，不是完整训练源码。不要因为原来共享 XR-1 解释器就跳过依赖重建。
- **FastWAM**：安装 `FastWAM/pyproject.toml`，固定 Torch/CUDA/DeepSpeed 组合与 Wan2.2 基座，不能只提供 ActionDiT 文件。
- **StarVLA**：安装 `starvla/source/pyproject.toml`，补充该目录的 requirements；原目录是外部源软链接，本包已实体化拉取，不保留链接。
- **OpenWAM**：安装 `OpenWAM/pyproject.toml`、`requirements-runtime.txt` 和归档 vendor/OpenWAM。requirements 含范围而非哈希锁，需要重新锁定解析结果。
- **小米**：实际安装源为 `Xiaomi-Robotics-1/sonic/setup.py` 和 mibot 代码；`runtime-python` 仅作来源证据，禁止在本机照搬执行。FusedAdam、FlashAttention 按目标 CUDA/计算能力重新构建，本地安装回执不随公开副本上传；环境观察见 `manifests/model-environments.json`。

## 可复现安装的操作顺序

1. 选定并固定模型所需 CUDA/Python 基础镜像 digest。当前候选没有宣称提供这些 GPU 镜像。
2. 在联网的独立构建容器解析该模型依赖并下载 wheel、构建本地源码 wheel；保留每个产物的 SHA-256、编译参数和许可证。
3. 另起断网容器，用 `pip install --no-index --require-hashes --find-links /wheels -r requirements.lock` 安装下载的依赖；模型源只来自本候选快照。
4. 检查模块实际来源、CUDA 可用性、模型配置读取、转换器一个样例和一个训练 batch。
5. 将通过的锁文件/镜像/报告放入相应 `environments/<model>/`，再开放训练入口。

`environments/observed/*.txt` 是依赖观察记录，不是上述 `requirements.lock`。缺失 GPU wheel 或依赖闭包时应停止，不能回退使用宿主环境。
