# HumanoidDojo：3 个训练依赖的可复现获取流程

本补充提供 ANTLR Python runtime 4.9.3、evdev 1.6.1、LeRobot 0.3.3 的固定源码下载、断网构建与校验。**3/3 已从公开固定来源重新下载并构建，两次隔离构建的 wheel 逐字节一致。** 不需要公开或下载你们训练得到的模型权重。

这是独立的派生依赖版本 `dependency-build-v1-20261206`，没有替换 rc5 的历史 GPU 锁文件，也没有启用其训练命令。它补齐新的源码构建获取路径，不声称找回了历史三个 wheel 的公开二进制下载地址。旧 GitHub 路径的本轮匿名探测返回 404，不能作为已验证公开下载入口。

## 本轮验收范围

| 项目 | 结果 |
|---|---|
| 源码、构建工具与 ANTLR 许可下载 | 8 个输入，8,440,136 字节，固定 URL、版本/commit、文件大小与 SHA256；匿名获取通过 |
| 构建环境 | 固定 linux/amd64 Python 3.11.18 bookworm 镜像 digest；构建时无网络、无 GPU、输入只读 |
| 重复构建 | 两个新容器、两份输入目录，3 个产物逐字节相同 |
| 历史产物对照 | ANTLR 与 LeRobot 解包后的全部文件一致，但 ZIP 归档哈希不同；evdev 的三个编译扩展及 RECORD 不同 |
| CPU 检查 | 三个包导入、ANTLR 字符流、模拟 evdev 按键事件通过；不访问真实输入设备 |
| 保护检查 | 4 项通过：改动输入、覆盖已有输出、缺少构建包、输出到原 Dataset 目录均提前停止 |
| 完整训练环境 | 未下载完整 138 包环境，未做完整依赖安装、GPU 导入或训练复验 |

源码版本、来源与校验见 `build-inputs.json`。LeRobot 使用 songlin/lerobot 的固定 commit `09929d8057b044b53aecaf5c6d7eb71f99e8beb9`，没有改用 Hugging Face 主仓库最新版。历史 wheel 身份保留于 `sources.json`；新产物身份见 `derived-wheels.json`。

## 获取与构建

使用 Linux x86_64、Python 3.10+ 和 Docker。将下列绝对路径替换为实际路径。输入与输出目录相互独立，输出目录必须尚不存在、父目录已存在；不要位于原 Dataset 目录内。

```bash
# 约 8.4 MB；只下载源码/构建工具，不安装到本机 Python。
/usr/bin/python3 -I -B /absolute/supplement/dependencies.py fetch \
  --output /absolute/workspace/inputs

# 明确拉取固定编译镜像；镜像存储与临时构建需要额外空间。
docker --context default pull \
  python@sha256:6336fe3c7208be86d29f1fda369fd348790ecf7bdc7359f9b1cdb4eea53052a7

# 构建执行时断网；只写新目录及容器临时空间。
/usr/bin/python3 -I -B /absolute/supplement/dependencies.py build \
  --inputs /absolute/workspace/inputs \
  --output /absolute/workspace/build-a

# 再构建一次：每次均创建新容器，自动核对已冻结的新 wheel 哈希。
/usr/bin/python3 -I -B /absolute/supplement/dependencies.py build \
  --inputs /absolute/workspace/inputs \
  --output /absolute/workspace/build-b
```

构建输出包括 `wheels/`、`licenses/`、`build.log`、`build-receipt.json` 和 `container-receipt.json`。固定 SOURCE_DATE_EPOCH、构建工具版本、编译镜像和编译参数已写入配方。实际临时编译在容器 `/tmp`，不修改宿主机包、不使用宿主机 Conda、pip 缓存或原服务器安装环境。编译器与系统头文件来自固定镜像。

本轮固定为 CPython 3.11/Linux x86_64；evdev 包带本地编译扩展，不是已验收的跨架构或通用 manylinux 包。新包不能直接满足历史 GPU requirements.lock 的旧哈希。

## 接入后续 GPU 环境

新 `gpu-derived-wheels-manifest.json` 与 `gpu-derived-requirements.lock` 仍包含 138 个包，仅这 3 个构建包的文件大小/哈希发生替换。其余 135 个包的记录不变；新来源清单为 `gpu-derived-origins.json`。

```bash
# 先检查 3 个构建包和空间；不会创建目录或发起网络请求。
/usr/bin/python3 -I -B /absolute/supplement/prepare_wheelhouse.py \
  --built-wheels /absolute/workspace/build-b/wheels \
  --output /absolute/workspace/gpu-bundle --check-only

# 确认存储足够后才使用以下命令：下载约 3.82 GB 的全部依赖。
/usr/bin/python3 -I -B /absolute/supplement/prepare_wheelhouse.py \
  --built-wheels /absolute/workspace/build-b/wheels \
  --output /absolute/workspace/gpu-bundle
```

下载预检查只计算 wheel 下载空间，不包含后续镜像、模型基础资源和训练输出空间。完整下载命令本轮没有执行；不能把上述预检查通过写成全部 135 个外部地址已重新下载通过。新包准备完后，输出目录含 `wheels/`、`wheels-manifest.json`、`requirements.lock`，可供后续隔离镜像构建使用。

下一步需在新的候选副本中接入这个显式流程，完成完整环境兼容性检查；旧 rc5、历史训练收据及锁文件应保持原身份。evdev 的新二进制仅做了本轮最小 CPU 检查，不能据此继承旧 GPU 训练环境的验收结论。LeRobot 仅做轻量导入，没有安装其所有运行依赖或执行训练。

## 许可与材料

`licenses/` 保留本轮获取的 ANTLR BSD 许可、evdev BSD 许可、LeRobot Apache-2.0 许可。对应许可文件的来源及哈希见 `LICENSE-SOURCES.json`。包源码中的版权头保留不动；这些包不被重新授权为项目 MIT。补充工具的原创代码沿用项目 LICENSE。

本补充包只包含配方、工具、锁文件、许可和验收摘要，不包含模型权重、数据集、场景、编译镜像或 wheel 载荷。独立验收目录保留实际下载文件和生成的 wheel。本轮没有修改原数据、原场景或已封存候选，没有上传、推送或发布；最终发布仍由你手动完成。
