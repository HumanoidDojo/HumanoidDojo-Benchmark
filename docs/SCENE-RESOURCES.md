> rc4 归档资料：下文保留父候选的操作与验收描述，不表示本方法目录具备相同运行能力。请先阅读[当前范围](CURRENT-SCOPE.md)；以根 README 的入口说明为准。

# 场景与外部控制器依赖

本轮生成三个不含已识别控制器/渲染权重的场景派生包。场景、初态、控制源码和评分配置均原样保留。包的大小、SHA256、逐文件清单见 [资源目录](../resources/catalog.json)。下载地址尚待维护者手动发布后填写；这里不把本地封存文件算作公开下载通过。

|包|包含文件（含原完整清单）|另外获取的文件|
|---|---:|---:|
|主 40 任务渲染控制包|7,038|8|
|五指手渲染控制包|1,187|2|
|五指手 CPU 包|874|2|

主 40 任务物理包仍由候选原有 Git LFS/场景工具提供。主场景为 40 个任务、800 个初态槽位；五指手为 4 个任务、80 个槽位，不能将重复槽位计作独立初态。Isaac 安装材料是另一个显式依赖，本工具不安装到宿主 Python，也不修改宿主驱动。

## 验证与组装

先按 catalog 校验压缩包 SHA256，再将可信包解压到新的目录。解压目录包含 `DELIVERY.json` 和 `bundle/`；后者保留原完整清单，但暂缺列出的外部依赖。示例路径需替换为自己的独立工作区。

```bash
/usr/bin/python3 -I -B tools/prepare_scene_bundle.py verify \
  --delivery /srv/dojo-downloads/full40-delivery

# 该步骤由使用者获取第三方依赖；不向任何服务上传文件。
/usr/bin/python3 -I -B tools/fetch_scene_dependencies.py \
  --bundle full40-render-control \
  --output /srv/dojo-private/full40-dependencies

/usr/bin/python3 -I -B tools/prepare_scene_bundle.py prepare \
  --delivery /srv/dojo-downloads/full40-delivery \
  --dependencies /srv/dojo-private/full40-dependencies \
  --output /srv/dojo-private/full40-runtime
```

五指手将 `--bundle` 换成 `fivefinger-render-control` 或 `fivefinger-cpu`，分别指定新的输出目录。三个包必须使用各自对应的 `DELIVERY.json`，不能交叉使用。

获取工具仅访问清单中固定的 HTTPS 地址，以文件大小和 SHA256 校验；不读取 Hugging Face 凭据或本机缓存。OptiX 数据从固定 NVIDIA `.deb` 中提取单个已知成员，要求系统有 `dpkg-deb`，不安装该包。失败时保留本次新目录供排查，不改已有资源。

组装工具先验证公开部分、原清单绑定及全部显式外部依赖，再创建新输出；不会自动搜索旧服务器或本机目录。输出是私有运行材料，包含使用者获取的权重，**不得作为本项目无权重公开包重新上传**。运行时将这个目录作为只读 `bundle` 输入。其原完整清单与原组件字节一致，现有隔离启动器可继续做完整性检查；最终 GPU 运行结果仍需单独验收。

## 来源与身份

完整可执行下载记录见 [controller-acquisition.json](../resources/controller-acquisition.json)。本轮只接受与已冻结场景包 SHA256 相同的上游文件；固定一个当前可获取的 revision 不意味着将控制器换成最新版。

- SONIC 来自 [NVIDIA GEAR-SONIC](https://huggingface.co/nvidia/GEAR-SONIC)，encoder、decoder 的身份与已封存文件逐一匹配；保留原配套观测配置，不混用其他变体。
- GR00T WBC 来自 [NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl)，SIMPLE 控制器来自 [physical-superintelligence-lab/SIMPLE](https://github.com/physical-superintelligence-lab/SIMPLE)，固定 Git revision 和 LFS SHA256。
- OptiX 来源、包身份及版权文本保留在原场景包 `runtime/driver-data/`；依赖获取工具复核 `.deb` 与提取文件的两级哈希。

本轮分离和校验不重新授权第三方文件。已知权重排除清单不等于对所有 wheel 内嵌二进制的全面许可审查，剩余边界见 [许可材料记录](LICENSE-REVIEW.md)。
