# XR-1：八卡 H01 全量微调

```bash
cd /gaozt-test1/guoerxin/guobench/models/XR-1
bash train_h01.sh --dry-run          # 数据预检、打印真实八卡命令，不启动训练
bash train_h01.sh --validate         # CPU 数据、视频、tokenizer 和模型权重形状验证
bash train_h01.sh --smoke-steps 50   # 八卡试跑 50 个优化器步，输出 benchmark.json
bash train_h01.sh                    # 正式训练 40000 个优化器步
bash train_h01.sh --resume /gaozt-test1/guoerxin/guobench/alt/XR-1/H01/train40k_运行时间
```

- GPU：0–7，共八张卡；分布式端口 29671。
- 数据：`/gaozt-test1/guoerxin/guobench/Dataset.v1/apartment/50Hz/H01_box_lift_server_001_011_clean`，只训练 H01。原始数据只读。
- 初始化：本地 `XR-1-Stage2` 权重，使用官方 Stage3 下游微调路径（`stage1_supervised=false`），不运行 Stage1/Stage2 预训练。Stage3 的整个 VLA 主模型全量训练：视觉、语言、专家和状态投影均开启训练。
- 正式训练：40000 个优化器步，每 10000 步保存一次，得到四个 checkpoint；保存优化器、调度器、随机状态及推理用 `pretrained_model`。
- 默认 BF16、DeepSpeed ZeRO-2、每卡 batch 1、累积 4 次，有效 batch 32；AdamW 学习率 1e-4，cosine 调度，5% warmup。
- 输出：`/gaozt-test1/guoerxin/guobench/alt/XR-1/H01/<运行时间>/`。包含 `train.log`、`launch_plan.json`、`run_status.json`、`weight_loading.json`、`data_features.json`、`checkpoint-*`、`latest`。

## SONIC 数据适配

状态与 GR00T 使用同样的部位顺序：左腿、右腿、腰、左臂、右臂、左手、右手、重力投影，共 46 维。动作顺序为 motion_token（64）、左手（7）、右手（7），共 78 维。ego_view 映射为 XR-1 的 image_0，保留原生 50 帧预测长度。

官方预训练的状态和动作投影上限均为 32。适配器将状态投影扩为 46、动作输入/输出投影扩为 78，保留原有区域，新增加的权重区域置零并参与训练。其他主模型参数逐项校验、严格加载；Stage3 不使用的 Stage1 监督网络和 latent query 参数会明确记录为未使用。不会截断动作维度，也不会用冻结骨干的方式减少显存。

数据适配器按 H01 全数据计算 mean/std，在取样时归一化；统计量和完整字段顺序保存在 `data_features.json`。每个 action chunk 严格限制在当前 episode 内，末尾填充部分用布尔 mask 排除。推理输入须按保存的顺序及 mean/std 处理，输出动作须按保存统计量反归一化。恢复本适配模型可复用 `h01_training.build_policy(checkpoint/pretrained_model)`，与训练时相同地从本地 XR-1 权重初始化骨干。

源码在 `source/`，独立环境在 `.venv/`，使用官方要求的 Transformers 4.49.0；复用已有 PyTorch/CUDA，不修改 GR00T 环境。PaliGemma tokenizer/配置通过国内 ModelScope 直连下载并校验，模型参数从 XR-1 checkpoint 读取，不再重复加载完整 PaliGemma 基础权重。

50 步试跑使用独立目录；前 10 步预热，以第 11–50 步统计包含数据加载、梯度累积、同步的速度，排除保存耗时，记录各卡峰值显存。正式训练重新从原始预训练权重开始。启动前检查八张卡均已释放，不停止已有任务。

## H01–H08 混合数据测速

```bash
bash /gaozt-test1/guoerxin/guobench/models/XR-1/train_h01.sh --dataset h01-h08 --validate
bash /gaozt-test1/guoerxin/guobench/models/XR-1/train_h01.sh --dataset h01-h08 --smoke-steps 50 --global-batch-size 64
bash /gaozt-test1/guoerxin/guobench/models/XR-1/train_h01.sh --dataset h01-h08 --smoke-steps 50 --global-batch-size 128
```

混合模式使用 `Dataset.v1/apartment/50Hz` 下 H01–H08 的全部帧，按帧均匀洗牌并合并计算归一化统计量。各子集的语言指令和 episode 边界分别保留。全局 batch 等于 8 张卡 × 每卡微批大小 × 梯度累积次数。每卡微批默认 4，所以上述两组分别累积 2、4 次。

混合数据试跑只保存日志和 `benchmark.json`，目录位于 `/gaozt-test1/guoerxin/guobench/alt/XR-1/H01_H08`。

混合数据正式训练使用 `bash /gaozt-test1/guoerxin/guobench/models/XR-1/train_h01_h08.sh`。默认全局 batch 64、每卡 8、一次前向和反向完成一个优化器步。全量微调 40,000 步，在 10,000、20,000、30,000 和 40,000 步保存独立 checkpoint。权重在每个 checkpoint 的 `pretrained_model/model.safetensors`，同目录保存恢复训练所需的状态。恢复时用此脚本加 `--resume RUN_DIR`。

从终端启动会显示训练进度条。用 `bash /gaozt-test1/guoerxin/guobench/models/XR-1/train_h01_h08.sh --watch` 可查看后台任务，或在 `--watch` 后指定运行目录。监视模式下按 Ctrl+C 只退出监视。步数、loss、学习率和 checkpoint 写入记录保存在运行目录的 `train.log`。
