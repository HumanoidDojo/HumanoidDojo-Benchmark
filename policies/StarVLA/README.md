> rc4 归档资料：下文保留父候选的操作与验收描述，不表示本方法目录具备相同运行能力。请先阅读[当前范围](../../docs/CURRENT-SCOPE.md)；以根 README 的入口说明为准。

# StarVLA 训练材料与验收边界

本项目公开训练方法，不随包分发基础权重或训练产出。

- 源码逐文件身份：`source-files.json`。
- 配方及版本来源：`recipe-index.json`。
- 历史依赖版本：`environment-record.json`，不能直接等同于新机器安装通过。
- 本轮检查了 228 个源码文件；Python 3.10 语法解析通过 112 个文件。

当前状态：源码和历史训练方法已归档，尚未完成新候选的独立环境安装、V4 真实转换、短训练和闭环验收。不得列为正式可复现 baseline。

仍有 6 个模型源码文件含历史机器路径；不要在宿主直接执行归档脚本。安装及运行适配应在新容器内显式绑定源码、数据、基础模型与输出目录，缺资源报错，不回退到旧环境。

归档安装入口：
- libero_plus_requirements.txt（父候选引用未随本包提供：`../../benchmark/sources/models/starvla/source/examples/LIBERO-plus/eval_files/libero_plus_requirements.txt`）
- requirements.txt（父候选引用未随本包提供：`../../benchmark/sources/models/starvla/source/examples/Robotwin/eval_files/requirements.txt`）
- pyproject.toml（父候选引用未随本包提供：`../../benchmark/sources/models/starvla/source/pyproject.toml`）
- requirements.txt（父候选引用未随本包提供：`../../benchmark/sources/models/starvla/source/requirements.txt`）

语法审查发现两个 Franka 相机/机器人示例占位文件有缩进错误；它们不是本轮训练入口。未把存在这些示例解释为真实机器人支持已通过。
