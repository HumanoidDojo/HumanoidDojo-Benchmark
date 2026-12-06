# pi0.5 独立训练入口（候选，验收中）

当前入口用于 Dataset.v4 H01 的真实数据转换、50 步诊断训练、保存和独立重载。
验收完成前不列为已验证模型；没有闭环任务成功或正式 baseline 成绩声明。
仅发布训练方法、源码绑定和资源获取清单，不包含模型权重。

## 冻结输入

- Openpi 源码来自已归档的 LocoManiLab fork，commit `a8f841ef8aa1a7fc04156cf49f68977fd3750d51`；历史修改以 `policies/pi05/source-files.json` 为准。
- LeRobot commit `0cf864870cf29f4738d3ade893e6fd13fbd7cdb5`。原归档缺失的数据模块由 `source-supplement.json` 绑定的 18 个上游文件补齐，逐文件校验 Git blob 与 SHA-256。
- 基础参数：`weights-files.json` 固定官方 GCS 对象 generation、大小及 SHA-256，约 12.44 GB。使用者按上游许可自行下载；权重不进入仓库或交付包。
- Tokenizer：`tokenizer-files.json`，同样固定 GCS generation 与 SHA-256。
- 环境：`Dockerfile` 使用不可变基础镜像，`environment-files.json` 与 `requirements.lock` 固定新增依赖，离线安装后必须通过 `pip check`。基础镜像的公开获取方式仍需发布验收。

## 隔离边界

`run.py` 要求 `python3 -I -B`、显式源码目录、输入目录、新输出目录和不可变镜像 ID。
容器禁止网络，根目录与所有输入只读；输出和临时缓存独立，不挂载本机 Python、Conda、Hugging Face 缓存或原始数据根目录。
`prepare.py` 校验原始源码，再在输出内建立 overlay；它把 tokenizer 改为显式本地文件并拒绝远程资源回退。
缺文件、校验不符、输出已存在或 GPU 被占用时直接报错。

## 数据语义与训练配方

H01 使用全部 50 条训练示范（34,322 帧，50 Hz），不从中划出测试集。
输入 state 为 46 维；模型视图排除 gravity，并调整手臂/手的顺序得到 43 维。
动作保留 motion token 64 维、左手 7 维、右手 7 维；模型内部补零至 80 维。
动作块长度 16，末尾按同 episode 最后一帧填充。视频保持逐文件字节一致。
归一化只用这 50 条训练示范；动作统计按实际动作块出现次数计算精确分位数。
生成的 `conversion.json` 记录来源索引、语义名称、样本数及统计量哈希。

诊断配方使用全局 batch 8、8 张 GPU、50 步；保留历史学习率调度、EMA 与全参数更新设置。
原生参考配方为全局 batch 128、40,000 步，未在此候选重新验收。
两者均使用 pi0.5、action horizon 16、max token length 256。
基础参数加载时，仅允许明确记录的 action projection 形状差异；不静默跳过其他缺失或多余参数。

## 执行顺序

所有以下命令均在显式外部 workspace 中准备资源。`REPO` 与 `WORK` 必须为绝对路径且互不包含；
`IMAGE` 为本次构建确认过的 `sha256:...`，`DRIVER` 为经过校验的驱动 bundle。
训练数据由 V4 下载入口获取，并将该下载结果的完整文件清单保存到 `$WORK/binding/data.json`。

```bash
python3 -I -B "$REPO/portable/pi05/fetch_inputs.py" --repo "$REPO" --bundle tokenizer --output "$WORK/tokenizer" --receipt "$WORK/binding/tokenizer.json"
python3 -I -B "$REPO/portable/pi05/fetch_inputs.py" --repo "$REPO" --bundle weights --output "$WORK/weights" --receipt "$WORK/binding/weights.json"
python3 -I -B "$REPO/portable/pi05/run.py" convert --repo "$REPO" --data "$WORK/data" --binding "$WORK/binding" --tokenizer "$WORK/tokenizer" --output "$WORK/convert" --image "$IMAGE"
python3 -I -B "$REPO/portable/pi05/run.py" probe --repo "$REPO" --output "$WORK/probe" --image "$IMAGE" --driver-bundle "$DRIVER"
python3 -I -B "$REPO/portable/pi05/run.py" train --repo "$REPO" --data "$WORK/data" --binding "$WORK/binding" --tokenizer "$WORK/tokenizer" --weights "$WORK/weights" --output "$WORK/train" --image "$IMAGE" --driver-bundle "$DRIVER" --steps 50
python3 -I -B "$REPO/portable/pi05/run.py" reload --repo "$REPO" --data "$WORK/data" --binding "$WORK/binding" --tokenizer "$WORK/tokenizer" --checkpoint "$WORK/train/checkpoints/H01_v4/diagnostic50/50" --output "$WORK/reload" --image "$IMAGE" --driver-bundle "$DRIVER"
```

以实际 `training.json` 中的 checkpoint 相对路径为准。重载入口校验参数文件、源码补丁、数据、归一化及镜像身份，再对真实样本生成动作。
短训练成功、重载成功和闭环任务成功分别记录，不能互相替代。
发布由维护者手动完成；本入口没有上传或发布操作。
