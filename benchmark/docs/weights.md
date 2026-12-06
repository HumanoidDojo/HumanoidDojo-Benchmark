> rc4 归档资料：下文保留父候选的操作与验收描述，不表示本方法目录具备相同运行能力。请先阅读[当前范围](../../docs/CURRENT-SCOPE.md)；以根 README 的入口说明为准。

# 基础权重获取与身份核对

本版公开编号已迁移到 `user-reordered-20261128-v2`。下文来源路径、原始配方和规则证据仍保留运行编号；公开任务以 `public/tasks.json` 为准，接口说明见 [编号迁移协议](numbering.md)。

本步骤下载源码、配方和场景，不下载所有基础大模型。每模型的来源、可确认 revision、文件哈希及证据路径在 `manifests/base-weights.json`。权重统一放未来独立的 `/weights/<model>`，不要用本机缓存自动兜底。

| 模型 | 获取来源 | 必须注意 |
| --- | --- | --- |
| Psi0 | [USC-PSI-Lab/psi-model](https://huggingface.co/USC-PSI-Lab/psi-model)，子目录 `psi0/postpre.sonic1.0.unifolm.2609092156.40k` | 来源 README 可确认子目录；本次证据没有固定 revision/全文件哈希，发布前补齐 |
| XR-1 | [X-Humanoid/XR-1-Stage2](https://modelscope.cn/models/X-Humanoid/XR-1-Stage2) | 清单逐文件保存 Revision/Sha256/Size；不要误用 Stage1-UVMC；不能把各文件最后修改 revision 简化成同一仓库提交 |
| pi05 | `gs://openpi-assets/checkpoints/pi05_base/params` | Orbax 参数目录要完整，不能只下载一个文件；原链接本身不是不可变版本 |
| GR00T | [nvidia/GR00T-N1.7-3B](https://huggingface.co/nvidia/GR00T-N1.7-3B) | revision `2fc962b973bccdd5d8ce4f67cc63b264d6886495`；两片 safetensors 哈希已记录，配置/tokenizer 也必须配套 |
| FastWAM | [yuanty/fastwam](https://huggingface.co/yuanty/fastwam)，`ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt` | 还依赖 Wan2.2-TI2V-5B；当前未锁定两者全部文件版本 |
| 小米 | [XiaomiRobotics/Xiaomi-Robotics-1-5B](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-1-5B) | revision `ee21d524b5c52ac961d941e1bc7d6d92836c3d5e`；官方 60 维文件与 SONIC80 派生权重分开 |
| StarVLA | 原 `pretrained` 目录的来源尚待核实 | 已收集历史来源记录；不能用任意 Qwen 或其他 StarVLA checkpoint 冒充原基座 |
| OpenWAM | [OpenWAM/OpenWAM-Alpha-Pretrain-Foundation-Model](https://huggingface.co/OpenWAM/OpenWAM-Alpha-Pretrain-Foundation-Model) | revision `52df4e66c82c5c8b480adcc8d01f4db7415dfb56`；需 config、checkpoint 与 tokenizer，文件哈希仍需补齐 |

## 获取操作

在单独的联网下载环境中安装并固定 Hugging Face/ModelScope 下载客户端，下载目标只允许指向新建资源目录。不要在评分容器内临时开启网络。以下是已知固定 revision 的下载示例，执行前确保目标盘空间足够：

```bash
hf download nvidia/GR00T-N1.7-3B \
  --revision 2fc962b973bccdd5d8ce4f67cc63b264d6886495 \
  --local-dir ./weights/GR00T-N1.7-3B

hf download XiaomiRobotics/Xiaomi-Robotics-1-5B \
  --revision ee21d524b5c52ac961d941e1bc7d6d92836c3d5e \
  --local-dir ./weights/Xiaomi-Robotics-1-official

hf download OpenWAM/OpenWAM-Alpha-Pretrain-Foundation-Model \
  --revision 52df4e66c82c5c8b480adcc8d01f4db7415dfb56 \
  --local-dir ./weights/OpenWAM-Alpha
```

这些命令未在本次执行，也不是下载完整性证明。下载后按清单核对大小和 SHA-256，再生成整个资源目录清单；缺 revision/哈希的项先补证据，再锁定，不使用浮动 `main` 冒充冻结版本。

小米官方文件 SHA-256：`94d55a79122050a654b379664b644e874ff90d64ccd30a6a633f816555bcecf7`。历史 SONIC80 变换后文件 SHA-256：`94374422631f36c1fa6167d6f3733a6bdd46072d85e25d31f3338e7eb6783982`。变换源码在 `sources/models/Xiaomi-Robotics-1/sonic/tools/widen_action_dim.py`；需同时冻结脚本、输入、参数和输出，不能把官方下载文件重命名当作 80 维权重。

上游权重与第三方代码、数据、资产分别保留自己的许可与获取条件。本地保存了来源证据，不代表已经替项目选定可重新分发的统一许可证。
