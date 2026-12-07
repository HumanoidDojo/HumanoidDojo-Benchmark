# HumanoidDojo full40 渲染与控制补充包

覆盖四大场景的40项公开任务。公开编号以 `task-numbering.json` 的 `public_to_runtime` 为准；包内物理场景沿用原运行编号与原文件，不改写物理场景、初态或数据集。任务策略、基础模型训练与正式评分不属于本包的控制测试。

## 独立安装

主机需要 Linux x86_64、Python 3 标准库、zstd、Docker、NVIDIA 驱动及 NVIDIA Container Toolkit。Python依赖只来自锁定容器或显式指定的独立 Isaac 安装目录，不读主机虚拟环境、HOME、PYTHONPATH或远程工程。

1. 准备 `runtime/base-image.txt` 固定 digest 的基础镜像。首次获取基础镜像需要联网；镜像本体不在压缩包内。
2. 在交付目录执行 `python3 -I -B rebuild.py --source bundle --output /your/new/control-install`。使用随包 wheel 与系统包离线构建控制镜像。输出必须是新目录。
3. 若需 Isaac 渲染，另准备配套 `isaac-runtime`（复用已封存的146个wheel材料），重建时增加 `--isaac-runtime /your/isaac-runtime`。它会安装到新的独立目录，不使用宿主 pip。材料身份见 `runtime-components.json`。
4. 在重建后的 bundle 内执行 `python3 -I -B prepare_scenes.py --output /your/new/full40-scenes`，解包并校验原40场景/800初态，约需14.84 GB。需要磁盘空间，不创建软链接绕过依赖。

本包中的 `runtime/*-image.txt` 记录验收机的镜像ID；其他机器应通过重建生成自己的ID。镜像重建成功不代表该机器已经通过渲染与控制验收。

本包不包含 NVIDIA OptiX 降噪二进制（nvoptix.bin），请按 runtime/driver-data/source.json 从 NVIDIA 官方源自行下载并校验 570.211.01 版 OptiX 降噪文件（见 `runtime/driver-data/source.json`）。实际验收驱动为570.211.01；其他驱动组合需重新验收，不隐式读取主机降噪权重。

## 验收命令

在重建后的 bundle 中运行：

```bash
python3 -I -B run.py --mode assets --scenes /your/full40-scenes --output /your/new/asset-check
python3 -I -B run.py --mode control --scenes /your/full40-scenes --output /your/new/control-check --gpu 0
python3 -I -B run.py --mode isaac --scenes /your/full40-scenes --states /your/control-check --isaac-environment /your/isaac-environment --output /your/new/isaac-check --gpu 0
```

默认覆盖40项任务；控制和Isaac检查可通过 `--tasks H01 O01` 指定公开编号子集。场景资源全部核对SHA256；渲染必须接受同一包、同一场景产生的控制回执。输出目录不得已存在或与任何输入重叠。所有输入及容器根目录只读，容器网络禁用，仅显式输出目录和临时目录可写。

## 控制与渲染接口

`python/full40.py:environment(public_task, scenes, trial)` 加载冻结MJB和初态，返回环境、原SONIC适配器、任务与初态元信息。`control_step(env, adapter, controller, action78)` 接受64维SONIC latent及14维Dex3手指目标，执行一个50 Hz控制周期（10个500 Hz物理步）。模型实际关节观测为29身体+14手指；各VLA模型的padding与归一化不属于这一底层接口。

适配器沿用原服务器控制逻辑：在内存中设置SONIC电机参数、手指伺服、任务接触参数及原抓取辅助。磁性板和白板逻辑保持原样；磁性、接触和辅助不应被解释成纯粹无辅助操作。MJB/NPZ文件始终只读且哈希不变。

控制检查每任务选 trial 0，运行2秒站立保持和1秒小幅手指目标变化；检查有限值、原失衡阈值、力矩限制、双手响应与非法动作拒绝。保存初态、站立结束和最终三个诊断快照。这些稀疏快照仅用于图像验收，不能作为逐物理步正式评分轨迹。

Isaac检查沿用原 full40 Figure Dojo 渲染入口的USD、物体绑定、相机位姿与场景光照/曝光设置，用640×480策略相机生成图像。MuJoCo负责物理，Isaac/PhysX不推进物理时间。静态预热用于材质与路径追踪收敛；不声称持续帧率达标或与原视频逐像素一致。

## 验收与发布边界

完成数量及最终是否通过，以交付根目录 `ACCEPTANCE.md`、`DELIVERY.json` 和 `accepted/` 为准。开发预检不替代最终封存版本验收。真实策略成功率、40×20全初态控制测试、正式逐步评分不包含在本次短控制测试中。

原数据集没有挂载进测试容器。本包不自动推送GitHub、不改变数据托管权限、不创建Release；最终发布由项目所有者手动完成。第三方资产的许可范围独立于项目代码，参见 `THIRD_PARTY.md`。
