> rc4 归档资料：下文保留父候选的操作与验收描述，不表示本方法目录具备相同运行能力。请先阅读[当前范围](../../docs/CURRENT-SCOPE.md)；以根 README 的入口说明为准。

# 运行隔离与检查边界

本版公开编号已迁移到 `user-reordered-20261128-v2`。下文来源路径、原始配方和规则证据仍保留运行编号；公开任务以 `public/tasks.json` 为准，接口说明见 [编号迁移协议](numbering.md)。

下载/汇编与运行验证分开：`../build/` 的脚本只负责读远端文件、写本候选目录、生成清单；未在宿主导入模型训练包。运行下载的评分代码时使用 `isolated.sh` 的 Docker 容器。

- 基础镜像固定 digest，Python 3.12.16；原评分环境记录为 Python 3.12.1，补丁版本差异已在报告中披露。MuJoCo 固定 3.3.1。
- 启动参数关闭网络、去除 capabilities、禁止权限提升、根文件系统只读，以当前非 root UID/GID 执行；限制 8 GB 内存、4 CPU、256 进程。
- 只挂载 `/bundle`（只读）和一个输出目录 `/output`（可写），不挂载 home、Conda、系统 site-packages、其他项目、SSH agent、Docker socket 或 GPU。
- 使用 `python -I -B`；wheel 安装到容器 `/tmp/packages`，`--no-index --require-hashes`。所有轮子事先与服务器 SHA-256 一致，再在每次运行时检查。
- `/tmp` 是容器生命周期内的 tmpfs，需要 `exec` 以加载 wheel 中的共享库；容器结束即消失。缓存路径也全部指向 `/tmp`。
- 检查 numpy、scipy、mujoco、pandas、pyarrow、Pillow、zstandard 实际导入路径都在 `/tmp/packages`，原服务器和本机用户目录不可见。

隔离不等于不依赖宿主内核：仍依赖 Linux、Docker 引擎及 CPU。未来 GPU 训练必须另外固定 CUDA 镜像、驱动兼容范围与扩展编译方式；当前未开放 GPU，也未复用本机 CUDA/Conda。

`verify` 检查来源文件、wheel 安装、40 任务规则预算、8 类评分分支和 800 初态文件哈希。`verify-scenes` 检查完整场景归档、40 个 MJB 加载、800 组 model/data 状态数组（含 data_qpos/data_qvel）的维度与有限值，每任务首个初态执行一次 `mj_forward`。它不验证图像、控制器、任务可达性或策略成功率。

`manifests/package-files.json` 是本地封存清单（不含清单自身），用于发现后续修改，不是外部签名。来源真实性依赖现有 SSH 主机身份和源服务器；哈希只能证明本次下载的一致性。
