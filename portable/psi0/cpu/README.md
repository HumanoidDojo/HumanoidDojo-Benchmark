# Psi0 独立 CPU 转换

当前使用方法见 [转换快速开始](../../../docs/PSI0-QUICKSTART.md)。

- dependencies.json：固定 PyPI wheels、哈希与镜像身份。
- dependencies.py：新目录下载/校验，禁止旧缓存和自动替代版本。
- run.py：显式源数据/依赖/输出路径；启动断网、无 GPU、只读输入容器。
- worker.py：临时安装固定依赖并调用原 convert.py；不加载训练 common.py 或模型快照。
- implementation.json：最小执行链的字节身份。

转换器保持原版本算法；新入口仅移除与转换无关的训练源码前置检查。训练入口没有因此启用。
