> rc4 归档资料：下文保留父候选的操作与验收描述，不表示本方法目录具备相同运行能力。请先阅读[当前范围](../../../docs/CURRENT-SCOPE.md)；以根 README 的入口说明为准。

# Psi0 基础权重获取与验证

基础权重是 Psi0 微调的起点：源码定义模型结构，权重提供已经学到的参数。这套配方使用已有 Psi0 模型继续训练，需要加载相同版本的基础模型、动作头及 CLIP 文本编码器。只使用 benchmark 的任务、场景、初态或评分器，不需要下载 Psi0 权重。从零初始化属于另一套训练实验，不能作为这套微调配方的复现。

本目录只提供来源清单、下载工具和验证证据，不包含权重文件。已有权重通过验证即可使用，不要求重复下载。

## 冻结来源

| 组件 | 上游 | 固定提交 | 文件数 |
|---|---|---|---:|
| Psi0 基础模型与动作头 | [USC-PSI-Lab/psi-model](https://huggingface.co/USC-PSI-Lab/psi-model/tree/74d7abaa61b51dfe4e95f539a83738c276ce27b2/psi0/postpre.sonic1.0.unifolm.2609092156.40k) | `74d7abaa61b51dfe4e95f539a83738c276ce27b2` | 13 |
| CLIP 文本编码器 | [openai/clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41) | `32bd64288804d66eefd0ccbe215aa642df71cc41` | 7 |

共 20 个文件、12,950,613,555 字节（约 12.95 GB）。每个文件的路径、大小、SHA256、固定版本下载地址及上游对象标识见 [manifest.json](manifest.json)。文件可直接使用，不需要权重格式转换。

清单覆盖此次训练所用的精确快照，不是整个上游仓库。CLIP 只取文本编码器所需的模型、配置和 tokenizer 文件，不包含其他格式的重复权重或视觉预处理配置。

## 获取或复用已有权重

在仓库根目录执行，使用 Python 3.10 或更新版本的系统 Python：

```bash
/usr/bin/python3 -I -B portable/psi0/weights/manage.py download \
  --output /srv/dojo-downloads/psi0-weights
```

输出必须是仓库、原始数据集和已有模型目录以外的新目录；至少预留 13.22 GB 空间。下载后生成 `foundation/`、`clip/` 和 `download-status.json`。只有所有文件通过完整校验，状态才会变成 `passed`。网络暂时失败最多重试三次；校验失败立即报错，不把 `.part` 文件当作有效权重。不覆盖已有目录，不隐式续传或读取 Hugging Face 缓存。

如果已经有权重，只执行只读验证，将回执写入另一个新路径：

```bash
/usr/bin/python3 -I -B portable/psi0/weights/manage.py verify \
  --foundation /srv/dojo-downloads/psi0-weights/foundation \
  --clip /srv/dojo-downloads/psi0-weights/clip \
  --receipt /srv/dojo-checks/psi0-weights-verified.json
```

验证严格匹配文件清单，拒绝缺失、多余、软链接、大小不符及 SHA256 不符的文件。验证通过后，将两个目录作为 [训练入口](../README.md) 的显式权重参数。训练入口的 `plan` 只做结构预检，不能替代这里的全文件校验。

工具仅使用 Python 标准库，并强制 `-I` 隔离宿主 Python 包。训练和验收的容器继续使用只读权重挂载、断网及独立输出目录，不改原数据集或原权重。

## 已完成验证及范围

- 服务器已有的全部 20 个文件完成完整 SHA256 校验，与固定提交的上游 LFS SHA256 或 Git blob 标识一致。
- 使用固定 digest 的 Python 容器，在断网、只读代码和权重挂载下完成全文件校验；不挂载原始训练数据。
- 17 个小文件完成实际 HTTPS 下载及 SHA256 验证；3 个大权重仅验证下载端点响应和长度，没有再次下载约 12.93 GB 的大文件。因此不声称完成全量网络重下载测试。
- 5 项测试覆盖输出保护、损坏或截断文件、额外文件与软链接、网络重试以及禁止覆盖。

证据见 validation/acceptance.json（父候选引用未随本包提供：`validation/acceptance.json`）。之前的 50 步 GPU 短训练报告保持原样，本次补充来源和全文件校验，不增加正式训练或评分结果。

## 分发说明

基础权重由使用者从上游获取，不随 Git 或补充包分发。核验时 Psi0 上游缺少模型卡，所选权重目录未提供明确许可文件；CLIP 的模型卡及其链接不应被当作本仓库对权重的再授权。仓库根 MIT 许可证不自动适用于这些权重。权重再分发许可仍需在正式发布审查中确认。
