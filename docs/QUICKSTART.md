> rc4 归档资料：下文保留父候选的操作与验收描述，不表示本方法目录具备相同运行能力。请先阅读[当前范围](CURRENT-SCOPE.md)；以根 README 的入口说明为准。

# CPU 快速开始与验收

本地新候选尚未推送 main。审阅本轮完整包时先按 [候选包说明](CANDIDATE-REVIEW.md) 解压并校验；以下 Git 下载流程适用于对应文件已经由项目负责人上传后的版本。下载旧 main 不会自动取得本轮新增入口。

这一流程安装评分依赖、检查 40 项任务和 800 个初态，并运行数据元信息、场景和评分接口。数据与评分输入是合成样例；不会训练模型、调用 GPU 策略或产生正式 benchmark 成绩。

## 下载

需要 Linux x86-64、系统 Python 3.10+、Git、Git LFS 和可访问本机 Docker daemon 的权限。预计仓库实际文件约 1 GB，Git/LFS 对象还需要额外存储；建议下载与工作目录共预留至少 5 GB，Docker 镜像存储另计。

公开访问可用后，可以使用 HTTPS；受限访问期间需要仓库所有者授权的 GitHub 账户。认证仅用于下载，运行容器不会获得 SSH 密钥、令牌或用户 HOME。不要把私钥或令牌写入命令、配置或验收报告。

```bash
# 公开访问可用后：
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/HumanoidDojo/HumanoidDojo-Benchmark.git
cd HumanoidDojo-Benchmark
git lfs install --local
git lfs pull origin main
git lfs fsck
git rev-parse HEAD

# 已有 SSH 访问权限时，也可使用以下地址执行 clone：
# git@github.com:HumanoidDojo/HumanoidDojo-Benchmark.git
```

源码 ZIP 不保证包含 LFS 实体。只有小体积指针文件时不能运行；验收入口会明确提示先补下载。不要从本机其他项目复制同名文件来绕过校验。

## 安装与运行

在仓库根目录执行，先获取固定 digest 的 CPU 镜像，再指定一个全新的仓库外输出目录。这里的 `/srv/dojo-runs/cpu-001` 是示例路径，请替换成有写入权限的位置。

```bash
docker --context default pull "$(cat benchmark/runtime/image.txt)"
/usr/bin/python3 -I -B tools/accept_cpu.py --output /srv/dojo-runs/cpu-001
```

16 个评分依赖 wheel 直接来自本仓库 LFS，每次在临时容器中以 `--no-index --require-hashes` 安装。不会往宿主 Python/Conda 安装包。容器使用非 root 用户、只读代码、断网和独立临时目录；不申请 GPU。已存在的输出目录、仓库内输出和 Dataset 路径会被拒绝。

## 七项检查与结果

|步骤|检查内容|输出|
|---|---|---|
|core|封存文件哈希、离线安装、依赖来源、评分分支|`core/verification.json`|
|numbering|40 任务/129 阶段映射、240 合成评分对照、120 元信息对照、84 非法输入|`numbering/numbering-verification.json`|
|scenes|40 个模型加载、800 初态形状/有限值、每任务首个初态 forward|`scenes/scene-verification.json`|
|data|合成 episode 元信息编号迁移|`data/dataset.public.jsonl`|
|scene-index|公开任务到资源索引的解析|`scene-index/scenes-resolved.json`|
|scene-materialize|实际展开公开 R01 trial 0 的模型和初态，校验哈希|`scene-materialize/scene-assets/`|
|score|合成观测的阶段评分|`score/scores.jsonl`|

总结果在 `acceptance.json`。只有 `status: passed` 且七个步骤全部通过，才能认定本次 CPU 流程成功。每一步的 `console.log` 保留安装/运行输出，失败立即停止；不能用旧目录的通过报告替代新运行。

也可以按 [benchmark 原入口说明](../benchmark/README.md) 逐条执行。`benchmark/` 的来源描述在本次导出时做了去标识处理，包清单重新生成；规则、源码、场景和初态字节保持不变。验收脚本本身只读输入。

## 本流程没有证明的能力

- 完整 V4 数据和训练权重可匿名下载：需要单独验证数据托管权限、revision 和文件清单。
- Psi0 或其他模型的训练/推理：本候选的 Psi0 独立入口见 [真实样本流程](PSI0-QUICKSTART.md)，它有单独的安装/验证记录，不由这七项 CPU 检查代替。其他模型源码快照不等于可运行训练入口。
- RTX 渲染、控制器以及真实闭环成绩：本流程只加载物理模型，不启动这些系统。
- 独立机器复现：同一机器上的干净容器验收不能替代另一台机器的验收。

初态来源追查暂缓，正式独立性仍未充分验证。这个限制需要与正式结果一起披露，但不阻止使用本 CPU 接口。
