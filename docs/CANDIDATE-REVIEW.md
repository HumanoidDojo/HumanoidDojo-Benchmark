> rc5 当前更新：Psi0 CPU 转换已通过本轮真实样本验证。下文是旧候选资料；训练/评分/闭环仍不可据此声称本候选可运行。当前操作以根 README 和 docs/PSI0-QUICKSTART.md 为准。

> rc4 归档资料：下文保留父候选的操作与验收描述，不表示本方法目录具备相同运行能力。请先阅读[当前范围](CURRENT-SCOPE.md)；以根 README 的入口说明为准。

# 完整候选包的使用与审阅

候选 ID：`HumanoidDojo-public-export-rc2-20261206`。本包由 GitHub 基线 `d50a031b8d981ccc150149f7cf86fd549c4df873` 与已验收的本地 Psi0/V4 与 XR-1 训练方法补充材料组成，尚未提交或推送。GitHub main 当前不应被假定包含本包全部文件。

## 从完整包开始

交付的 `HumanoidDojo-candidate.tar.gz` 包含一个 `HumanoidDojo/` 目录及 LFS 实体文件，没有 `.git`、本机凭据或旧环境。它是完整审阅包，不是之前需要叠加基线的增量包。先在压缩包旁核对独立的校验文件，然后在新目录解压：

```bash
sha256sum -c HumanoidDojo-candidate.tar.gz.sha256
mkdir review-unpacked
tar -xzf HumanoidDojo-candidate.tar.gz -C review-unpacked
cd review-unpacked/HumanoidDojo
/usr/bin/python3 -I -B tools/check_candidate.py
```

校验脚本只使用标准库、离线读取，逐文件检查包内 `release/FILES.json`。清单不含它自身；应先核对外部压缩包哈希，不能把可同时修改的文件和清单当作第三方真实性证明。新生成结果须放在仓库外，检查器拒绝多余文件。导入 Git 后仅忽略 `.git` 元数据。

已提供 `dist/humanoiddojo-0.1.0rc2-py3-none-any.whl` 和统一 `humanoiddojo` CLI。先按 [安装说明](INSTALL.md) 在独立环境安装轻量入口；评分、转换和模型依赖仍在各自固定容器中。宿主仅需 Linux x86-64、系统 Python 3.10+、Docker；GPU 流程另外需要 NVIDIA 硬件及显式资源。

```bash
docker --context default pull "$(cat benchmark/runtime/image.txt)"
/usr/bin/python3 -I -B tools/accept_cpu.py --output /srv/dojo-runs/candidate-cpu
```

`/srv/dojo-runs/candidate-cpu` 仅为示例，替换为有权限且全新的仓库外路径。运行不会向宿主 Python/Conda 安装包。真实数据下载和转换按 [Psi0 快速开始](PSI0-QUICKSTART.md) 执行，凭据只用于下载；基础权重、数据本体、GPU 镜像及完整渲染资产不包含在压缩包中。

## 审阅要点

- [模块统计](../MODULES.md) 是本地候选内容，不是远端已上传清单。
- [支持状态](SUPPORT.md) 区分归档、已执行验证与正式结果。
- [许可材料核对](LICENSE-REVIEW.md) 记录保留的许可依据和待补材料，不宣称全部资源可再分发。
- [路径边界](PATH-BOUNDARIES.md) 解释历史绝对路径与实际入口的区别。
- [发布清单](RELEASE-CHECKLIST.md) 保留后续资源、模型、专项和独立机器验收项。

`benchmark/` 的封存说明代表 2026-12-04 阶段；最新进展以仓库根文档及对应的新证据为准。原始规则、场景、初态和模型源码不在本轮改写；部分溯源来源描述已移为私有引用，benchmark 包清单重新生成。

最终由项目负责人检查候选差异、处理未完成的分发材料、选择公开支持范围后，手动上传代码与资源并绑定 tag/Release。不要直接删除目标仓库已有内容，也不要把本包内的历史 0/100 诊断回合标成成功 baseline。

## 2026-12-06 资产审阅候选 rc3

当前交付候选为 `HumanoidDojo-asset-review-rc3-20261206`，CLI 仍为 `0.1.0rc2`。机器人、零售、椅子及总盘点材料已整合；详见[本轮补充及未完成项](ASSET-REVIEW-STATUS.md)。旧验收记录保留原身份。本轮没有上传、推送、发布或扩大运行验证范围。
