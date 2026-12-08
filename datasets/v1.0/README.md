> rc4 归档资料：下文保留父候选的操作与验收描述，不表示本方法目录具备相同运行能力。请先阅读[当前范围](../../docs/CURRENT-SCOPE.md)；以根 README 的入口说明为准。

# HumanoidDojo Dataset (v1.0)：固定版本下载与校验

`files.json` 冻结全部 **10,618 个文件、20,251,307,179 字节**；`manifest.json` 绑定 Hugging Face 数据仓库 `HumanoidLab/HumanoidDojo`、revision `40ac5eceae431d9e6c55fd044b380a146c682b39`、完整清单哈希和小样本选择。数据本体不打包进 Git 仓库。

训练政策为每个任务目录全部 50 条训练，无离线 validation/test 划分；30/50 Hz 是派生视图，不能算两批独立采集。评测初态独立性仍未充分验证，旧归档追查暂缓。

## H01 真实小样本

小样本选择 Main / Apartment / H01 / 30 Hz / episode 0，共 **6 个文件、2,192,793 字节**：原始 info、episodes、tasks、modality 元信息及一个 Parquet、一个视频。源元信息仍描述 50 条 episode，不改写成“完整单条数据集”；转换时必须显式选择 `--episodes 0`。来源统计文件不下载，Psi0 统计量重新从这条训练示范计算。

从仓库根目录运行，下载输出必须是一个全新的仓库外目录：

```bash
DOWNLOAD='/srv/dojo-downloads/h01-episode0'
/usr/bin/python3 -I -B tools/dataset.py download \
  --bundle h01-episode0 --output "$DOWNLOAD"
/usr/bin/python3 -I -B tools/dataset.py verify \
  --bundle h01-episode0 --output "$DOWNLOAD"
```

2026-12-06 已通过该固定版本的授权小样本下载及隔离转换，6 个文件全部匹配 SHA256；匿名访问尚未通过。若数据仓库仍受限，使用有读取权限的凭据文件显式下载：

```bash
/usr/bin/python3 -I -B tools/dataset.py download \
  --bundle h01-episode0 --output "$DOWNLOAD" \
  --token-file /secure/path/huggingface-token
```

不要把 token 内容粘贴到命令、仓库或日志中。工具不自动读取用户缓存、环境 token 或其他数据目录；凭据只发送给 HTTPS 的 huggingface.co，在跨域重定向时移除，不传给转换容器。401/403 会明确失败，不回退读取本机数据。凭据更新后可以重新执行，因为失败只清理本次临时下载目录，不留下可误认成功的输出。

## 下载后的路径布局

源目录 `Humanoid-Main ` 的末尾有空格，exFAT 等文件系统不允许这个名字。下载工具对每段路径作可逆的百分号编码，保存为 `Humanoid-Main%20`；URL 和清单保持原始逻辑路径，所有文件字节保持原样。`download-receipt.json` 记录布局和实际任务路径。编码不修改源数据，`%` 本身编码为 `%25`，不会和原有 `%20` 名字混淆。

本小样本的数据目录为：

```text
<DOWNLOAD>/dataset/Humanoid-Main%20/Apartment/H01/30hz
```

下载先在独立临时目录逐文件核对大小与 SHA256，全部通过后才生成完整输出及回执。`verify` 断网可运行，严格检查文件集合与全部哈希；不会信任旧下载回执来跳过内容检查。

## 完整数据

明确指定 `--bundle full` 才下载全量约 20.25 GB：

```bash
/usr/bin/python3 -I -B tools/dataset.py download \
  --bundle full --output /srv/dojo-downloads/v1.0-full
/usr/bin/python3 -I -B tools/dataset.py verify \
  --bundle full --output /srv/dojo-downloads/v1.0-full
```

受限访问时同样显式传入 `--token-file`。本轮没有全量重新下载，不能把小样本测试表述为全量网络交付验收。

数据包含 Main、夹爪、五指手和真机等不同视图；当前 Psi0 入口只接受 Main / 30 Hz。其他分支下载可用不代表模型输入、训练或闭环适配已经通过。

下一步见 [真实样本下载与 Psi0 转换](../../docs/PSI0-QUICKSTART.md)。基础权重仅在训练/推理时需要，下载样本和转换不需要 GPU 或基础权重。

## 数据使用说明

维护者于 2026-12-06 确认本数据由团队上传至上述仓库，可下载并用于训练。修改和再分发范围、明确的许可证标识尚未提供，本仓库不将代码的 MIT 许可套用到数据。历史下载回执可能记录旧别名 FOrElysias；本次入口改用维护者确认的 HumanoidLab 命名空间，revision、文件清单和全部文件 SHA256 不变。
