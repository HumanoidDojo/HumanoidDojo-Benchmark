> rc4 归档资料：下文保留父候选的操作与验收描述，不表示本方法目录具备相同运行能力。请先阅读[当前范围](../../docs/CURRENT-SCOPE.md)；以根 README 的入口说明为准。

# HumanoidDojo 五指手评分补充包

本包提供统一评分入口、冻结规则、五指手逐物理步 API 和离线 CPU 验收。它独立于原交付包；原数据集、轨迹、四十项场景和已封存五指手场景包不需要改名或改写。

## 当前完成范围

- `full40`：40 项任务、129 个阶段，使用原公开编号映射及原评分源码；输入为已经由观察器生成的 `observations.jsonl`，不是原始视频/训练 parquet。
- `fivefinger`：S01–S04、12 个阶段；评分版本 `s01-s04-stage-only-image-20261203`。公开任务与原生编号依次为 S01→ODEN、S02→S02、S03→S03、S04→COFFEE。
- `public/tasks.json` 合并提供 44 项任务的评分目录；两套 suite 必须显式选择，分别启动进程，避免同名模块污染。
- 五指手阶段权重为 `100*d*k/sum(d*k)`。已完成阶段获得全部阶段预算，不使用质量倍率或事件扣分。中断、缺证据、待复核等状态的正式得分为 `null`，不填 0。
- 只读接入现有 `guobench-replay-frame-physics-v2` 归档元信息，核对任务、权重、回合、种子、绑定哈希及冻结初态。低频归档返回 `needs_full_rate`；该返回只代表元信息接入检查，不代表模型/帧文件或阶段得分已验收。
- `guobench-lossless-physics-v1` 接口使用冻结的 MuJoCo 3.3.1 原生快照读回完整求解状态；不调用 `mj_forward` 或重跑控制以伪造遗漏帧。逐步连续性、终止步覆盖、模型和分块哈希必须通过。

**当前仍缺真实逐物理步回放验收。** 已核查的 320 条现有五指手归档全部为 12 fps；用户确认暂无完整轨迹。合成物理测试、评分聚合测试和元信息核对不能替代真实策略成功/部分失败/异常轨迹验证。本包是候选补充包，不代表该待验收项已经完成。

## 环境与安装

主机只需 Linux x86_64、Python 3 标准库与 Docker。容器 Python 3.12、MuJoCo 3.3.1、NumPy 2.2.5、SciPy 1.15.3、zstandard 0.25.0 等依赖全部由 `runtime/requirements.lock` 固定并校验 SHA256；11 个 wheel 已随包提供。原生快照适配器的源码、二进制、编译命令与版本在 `native/`。

初次在联网机器预取 `runtime/image.txt` 指定的精确 Docker 镜像（镜像本身不在本压缩包内）：

```bash
docker pull "$(cat runtime/image.txt)"
```

之后运行均为 `--pull never --network none`，容器根、输入和代码只读，临时安装仅发生在容器 `/tmp/packages`，只将指定新目录挂载为输出。没有 HOME/PYTHONPATH/本机虚拟环境或服务器目录回退。不可混入本机 pip 包。

## 统一命令

在解压后的本包目录运行，输入输出路径由调用方显式指定：

```bash
python3 -I -B score.py --suite fivefinger \
  --input /your/local/rollout --task S02 --trial 0 \
  --checkpoint Psi0_D_08_newS01_r03 --output /your/new/results

python3 -I -B score.py --suite full40 \
  --input /your/local/observer-events --output /your/new/full40-results
```

五指手输入目录结构：

```text
rollout/
  outcome.json
  outcome_binding.json
  trajectory/
    manifest.json
    model.mjb           # 完整逐步评分需要
    physics-*.bin.zst    # 完整逐步评分需要
```

`full40` 输入目录需有 `observations.jsonl`，每条记录包含 `episode_id`、`task_id`、明确的 `numbering_version`、`start_sim_time` 和 `observations`。沿用原始公开映射版本，见 `vendor/full40/manifests/task-numbering.json`。重复 episode 或错误阶段编号直接报错。

五指手结果在 `score.json`，四十项结果在 `scores.jsonl`；所有运行都有 `launch.json`、`exit.json`、`container.log` 与 `verification.json`。进程返回 0 表示请求处理成功；是否有正式成绩必须同时查看 `status` 和 `official_score`，`needs_full_rate` 不是评分通过。

## 在线逐物理步 API

`python/scoring.py:create_live(task, model, data, output_dir, max_control_steps=9000)` 返回冻结的 StageRuntime。调用者须在包内锁定环境加载正确场景与冻结初态，然后在开始控制前 `start()`，每一次 `mujoco.mj_step` 后立即 `capture_step()`，直到 `finished`。读取 `snapshot()` 不写文件；`finalize()` 只应使用专用输出目录。

此低层 API 接收调用者已有的 MuJoCo 对象，无法单凭对象证明原始场景文件哈希；正式评测须由上层归档保存并校验场景、初态与策略身份。不得把低频视频/状态插值后送入此接口。外部停止时调用 `finish('interrupted')`；不得伪报超时或成功以取得有效得分。

## 隔离验收

验收时显式提供此前五指手 CPU 场景包的 `bundle` 和本次私有元信息快照目录：

```bash
python3 -I -B score.py --suite verify \
  --input /your/local/metadata \
  --scenes /your/fivefinger_cpu_20261204/bundle \
  --output /your/new/verification
```

元信息快照按 `checkpoint/Sxx/00/{outcome.json,outcome_binding.json,trajectory/manifest.json}` 排列。它含内部溯源信息，仅保存在本次交付包外 `build/metadata`，未打入公共代码压缩包。`verify` 是针对这 320 条记录的本次验收入口，不是任意数据集大小的通用检查命令。正常评分命令不依赖这些测试数据。

## 后续补充真实轨迹的要求

每项任务优先提供一条完整轨迹，并覆盖成功、部分失败及异常情形。保留评分开始前第 0 步、之后每个物理积分步的完整求解状态/接触力、可变模型字段、真实结束步、身份绑定和全部块哈希；格式及 ABI 需与本包兼容。30/50 Hz 训练 parquet、12 fps 回放文件和触觉观测均不能单独替代这些记录。重新采集属于后续工作，需要用户先确认；本轮没有启动采集或策略训练。
