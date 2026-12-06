> rc7 运行入口与已验收范围见 [最小训练与推理验收](../../docs/RUNTIME-ACCEPTANCE.md) 和 `resources/model-status.json`。下方保留模型方法/配方资料，不能据此扩大本轮验收结论。

> rc4 归档资料：下文保留父候选的操作与验收描述，不表示本方法目录具备相同运行能力。请先阅读[当前范围](../../docs/CURRENT-SCOPE.md)；以根 README 的入口说明为准。

# Psi0 训练材料与验收边界

本项目公开训练方法，不随包分发基础权重或训练产出。

- 源码逐文件身份：`source-files.json`。
- 配方及版本来源：`recipe-index.json`。
- 历史依赖版本：`environment-record.json`，不能直接等同于新机器安装通过。
- 本轮检查了 1060 个源码文件；Python 3.10 语法解析通过 774 个文件。

可执行的隔离转换、训练和重载方法见 [Psi0 入口](../../portable/psi0/README.md)。本轮新 H01 全 50 条训练验收单独记录；正式 baseline 与全任务结果不能从 smoke 测试推导。

归档安装入口：
- requirements-dp.txt（父候选引用未随本包提供：`../../benchmark/sources/models/Psi0/baselines/dp/requirements-dp.txt`）
- requirements-dreamzero.txt（父候选引用未随本包提供：`../../benchmark/sources/models/Psi0/baselines/dreamzero/requirements-dreamzero.txt`）
- requirements-openpi.txt（父候选引用未随本包提供：`../../benchmark/sources/models/Psi0/baselines/pi05/requirements-openpi.txt`）
- pyproject.toml（父候选引用未随本包提供：`../../benchmark/sources/models/Psi0/pyproject.toml`）
- pyproject.toml（父候选引用未随本包提供：`../../benchmark/sources/models/Psi0/real/pyproject.toml`）
- pyproject.toml（父候选引用未随本包提供：`../../benchmark/sources/models/Psi0/src/InternVLA-M1/pyproject.toml`）
- pyproject.toml（父候选引用未随本包提供：`../../benchmark/sources/models/Psi0/src/egovla/VILA/pyproject.toml`）
- pyproject.toml（父候选引用未随本包提供：`../../benchmark/sources/models/Psi0/src/egovla/pyproject.toml`）
